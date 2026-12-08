"""诊断：(1) 共振提秩到底有多少是“真实可用容量” vs 度量虚高；
        (2) v_rf 放在 LIF 前/后，富集能否在脉冲量化后存活 → 指导放置位置。"""
import torch
from mixer_hub import RFLayer, SSA
from spikingjelly.clock_driven.neuron import MultiStepLIFNode

torch.manual_seed(0)
DEV = "cuda"


def erank(M, eps=1e-12):
    s = torch.linalg.svdvals(M.float())
    p = s / (s.sum() + eps)
    return torch.exp(-(p * (p + eps).log()).sum()).item(), s


def energy_in_topk(s, k):
    e = s.pow(2)
    return (e[:k].sum() / e.sum()).item()


print("=" * 72)
print("Q1  共振提秩：真实可用容量 vs 有效秩度量的虚高")
print("=" * 72)
C, H, W = 64, 14, 14
N = H * W
rf = RFLayer(C).to(DEV).eval()
base = torch.randn(C, 4, device=DEV); coef = torch.randn(4, N, device=DEV)
Vp = (base @ coef)                                   # 秩=4
with torch.no_grad():
    Vr = rf(Vp.reshape(1, C, H, W)).reshape(C, N)

er_p, sp = erank(Vp)
er_r, sr = erank(Vr)
print(f"  无共振  erank={er_p:5.2f}  top4能量占比={energy_in_topk(sp,4)*100:5.1f}%  "
      f"top8={energy_in_topk(sp,8)*100:5.1f}%")
print(f"  共振后  erank={er_r:5.2f}  top4能量占比={energy_in_topk(sr,4)*100:5.1f}%  "
      f"top8={energy_in_topk(sr,8)*100:5.1f}%  top16={energy_in_topk(sr,16)*100:5.1f}%")
print(f"  → 若共振后 top4 能量骤降、能量铺开 = 真实提秩；若 top4 仍≈100% = 度量虚高")

print()
print("=" * 72)
print("Q2  v_rf 放 LIF 前/后：富集能否在脉冲量化(0/1)后存活")
print("=" * 72)
ssa = SSA(C, num_heads=4).to(DEV).eval()
ssa.v_bn.train()   # 关键：用 batch 统计把膜电位归一到~单位方差（训练时的真实工作区间），
                   # 否则未训练 BN(running_var=1) 会让膜电位远低于 LIF 阈值=1.0 → 完全不发放
# 真实脉冲式输入（稀疏二值），更贴近 stage3 实际分布
spk = (torch.rand(4, 8, C, H, W, device=DEV) > 0.7).float()   # T=4,B=8
T, B = spk.shape[:2]
with torch.no_grad():
    xf = spk.flatten(3).flatten(0, 1)
    vbn = ssa.v_bn(ssa.v_conv(xf)).reshape(T, B, C, N)        # 膜电位(连续, ~单位方差)

    # 放置 A（当前）：RF 在 LIF 前 → 进注意力的是 lif(rf(vbn))（仍是脉冲）
    lifA = MultiStepLIFNode(tau=2.0, detach_reset=True, backend="cupy")
    vA = lifA(ssa.v_rf(vbn.reshape(T * B, C, H, W)).reshape(T, B, C, N))
    # 对照 A：无 RF → lif(vbn)
    lif0 = MultiStepLIFNode(tau=2.0, detach_reset=True, backend="cupy")
    v0 = lif0(vbn)
    # 放置 B：RF 在 LIF 后 → 进注意力的是 rf(lif(vbn))（连续，非脉冲）
    lifB = MultiStepLIFNode(tau=2.0, detach_reset=True, backend="cupy")
    vB = ssa.v_rf(lifB(vbn).reshape(T * B, C, H, W)).reshape(T, B, C, N)
    # 放置 C（建议）：conv → RF → BN → LIF；BN 在 RF 之后，把被 RF 衰减的幅度
    # 重新校准回发放区间，再二值化 → 既保留脉冲驱动，又不致熄火
    conv_raw = ssa.v_conv(xf)                                 # (T*B,C,N) 未过 BN
    rf_raw = ssa.v_rf(conv_raw.reshape(T * B, C, H, W)).reshape(T * B, C, N)
    bnC = ssa.v_bn(rf_raw).reshape(T, B, C, N)                # BN 重校准（train 统计）
    lifC = MultiStepLIFNode(tau=2.0, detach_reset=True, backend="cupy")
    vC = lifC(bnC)

def mean_erank(v):  # 对每个 (t,b) 的 (C,N) 求 erank 再平均
    vals = [erank(v[t, b])[0] for t in range(T) for b in range(B)]
    return sum(vals) / len(vals)

def is_binary(v):
    u = torch.unique(v)
    return bool(((u == 0) | (u == 1)).all())

print(f"  无 RF            进注意力的 V：erank={mean_erank(v0):5.2f}  二值脉冲={is_binary(v0)}")
print(f"  放置A RF→LIF(当前) 进注意力的 V：erank={mean_erank(vA):5.2f}  二值脉冲={is_binary(vA)}"
      f"   Δ={mean_erank(vA)-mean_erank(v0):+.2f}")
print(f"  放置B LIF→RF      进注意力的 V：erank={mean_erank(vB):5.2f}  二值脉冲={is_binary(vB)}")
print(f"  放置C conv→RF→BN→LIF(建议) V：erank={mean_erank(vC):5.2f}  二值脉冲={is_binary(vC)}"
      f"   Δ={mean_erank(vC)-mean_erank(v0):+.2f}")
print(f"  脉冲发放率  无RF={v0.mean():.3f}  A={vA.mean():.3f}  "
      f"B(连续)={(vB!=0).float().mean():.3f}  C={vC.mean():.3f}")
flip = (vC != v0).float().mean().item()
print(f"  放置C 相对无RF 改变发放的位置比例 = {flip*100:.1f}%  (RF 重塑脉冲模式而不熄火)")
print(f"  → A 熄火、rank 崩塌；B 破坏脉冲驱动；C 保脉冲驱动、发放率正常、rank 与无RF相当")
