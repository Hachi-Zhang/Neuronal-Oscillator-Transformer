"""
轻量监控：训练时跟踪 stage3 各 SSA 块的机制健康度
  - v_lif / k_lif 发放率（脉冲是否健康，RF 有没有把 V 压熄火）
  - 双向衰减 λ_f / λ_b 均值（衰减强度往哪走）
  - RF 逐通道增益 gain 均值（幅度补偿是否被学起来）

设计为非侵入式：发放率用 forward hook 采集（不改 SSA.forward），
λ / gain 直接读参数。发放率在 GPU 上累加、每个 epoch 末只同步一次，开销可忽略。

用法（train.py）：
    from spike_monitor import SpikeMonitor, collect_decay_gain_stats
    monitor = SpikeMonitor(model_without_ddp)
    ...每个 epoch 训练后：
    fire = monitor.report_and_reset()              # dict: 聚合+逐块发放率
    dg   = collect_decay_gain_stats(model_without_ddp)
    wandb.log({**fire, **dg}, step=epoch+1)
"""
import torch
from mixer_hub import SSA


class SpikeMonitor:
    def __init__(self, model, stride: int = 10):
        """stride: 每隔多少次该块的 forward 采样一次发放率（降低 kernel 启动开销）。
        自计数，无需在训练循环里手动调用——对 train.py / utils.py 零侵入。"""
        self.stride = max(1, stride)
        self._sum = {}      # key -> GPU 标量张量累加
        self._cnt = {}      # key -> 已采样次数
        self._calls = {}    # key -> forward 调用次数（用于 stride 采样）
        self.handles = []
        idx = 0
        for m in model.modules():
            if isinstance(m, SSA):
                name = f"ssa{idx}"
                self.handles.append(m.v_lif.register_forward_hook(self._mk(f"{name}/v")))
                self.handles.append(m.k_lif.register_forward_hook(self._mk(f"{name}/k")))
                idx += 1
        self.n_ssa = idx

    def _mk(self, key):
        def hook(mod, inp, out):
            c = self._calls.get(key, 0)
            self._calls[key] = c + 1
            if c % self.stride != 0:
                return
            with torch.no_grad():
                s = out.detach().float().mean()           # GPU 标量，不同步
                if key in self._sum:
                    self._sum[key] = self._sum[key] + s
                    self._cnt[key] += 1
                else:
                    self._sum[key] = s
                    self._cnt[key] = 1
        return hook

    def report_and_reset(self):
        per = {f"fire/{k}": (self._sum[k] / self._cnt[k]).item() for k in self._sum}
        v = [val for k, val in per.items() if k.endswith("/v")]
        kk = [val for k, val in per.items() if k.endswith("/k")]
        agg = {}
        if v:
            agg["fire/v_mean"] = sum(v) / len(v)
            agg["fire/v_min"] = min(v)          # 最易熄火的块
            agg["fire/v_max"] = max(v)
        if kk:
            agg["fire/k_mean"] = sum(kk) / len(kk)
        self._sum.clear(); self._cnt.clear(); self._calls.clear()
        return {**agg, **per}

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def collect_decay_gain_stats(model):
    lam_f, lam_b, gains = [], [], []
    for m in model.modules():
        if isinstance(m, SSA):
            lam_f.append(torch.sigmoid(m.decay_f.detach()).mean().item())
            lam_b.append(torch.sigmoid(m.decay_b.detach()).mean().item())
            rf = getattr(m, "v_rf", None)
            if rf is not None and hasattr(rf, "gain"):
                gains.append(rf.gain.detach().mean().item())
    out = {}
    if lam_f:
        out["decay/lambda_f_mean"] = sum(lam_f) / len(lam_f)
        out["decay/lambda_b_mean"] = sum(lam_b) / len(lam_b)
    if gains:
        out["rf/gain_mean"] = sum(gains) / len(gains)
        out["rf/gain_min"] = min(gains)
        out["rf/gain_max"] = max(gains)
    return out
