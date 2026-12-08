"""version1 自检：共振(RFLayer) + softmax-free LION 双向衰减 注入 SpikeBERT 注意力后的连通性。

环境：source /data/L202500354/zhangdh/miniconda3/bin/activate spikelm   （需 GPU：SpikeLinear 内部 .cuda()）
用法：python smoke_test_attn.py

验证：
  1. BertModel 前向输出 [B, N, hidden]
  2. 含 padding 时数值有限
  3. loss.backward() 成功，且 v_rf / decay_f / decay_b 梯度非 None 且有限
  4. softmax-free 与 softmax 回退两条路径都通
"""
import torch
from transformers.models.bert.configuration_bert import BertConfig
from spike_bert import BertModel


def make_config(lion_softmax_free=True, use_rf=True, use_lion=True):
    cfg = BertConfig(
        hidden_size=768, num_hidden_layers=2, num_attention_heads=12,
        intermediate_size=3072, max_position_embeddings=512, vocab_size=30522,
    )
    # SpikeBERT 量化/脉冲相关（与 run_pretrain.py 一致）
    cfg.weight_bits = 32
    cfg.input_bits = 2
    cfg.clip_init_val = 2.5
    cfg.weight_layerwise = True
    cfg.input_layerwise = True
    cfg.quantize_act = True
    cfg.clip_val = 1.0
    cfg.T = 4
    cfg.is_decoder = False
    # version1 开关
    cfg.use_rf = use_rf
    cfg.use_lion = use_lion
    cfg.lion_softmax_free = lion_softmax_free
    return cfg


def run_once(tag, **kw):
    cfg = make_config(**kw)
    model = BertModel(cfg, add_pooling_layer=False).cuda().train()

    B, N = 4, 16
    input_ids = torch.randint(0, cfg.vocab_size, (B, N), device='cuda')
    attention_mask = torch.ones(B, N, device='cuda')
    attention_mask[:, N // 2:] = 0           # 后半为 padding，检验掩码路径

    out = model(input_ids=input_ids, attention_mask=attention_mask)
    hs = out.last_hidden_state
    assert hs.shape == (B, N, cfg.hidden_size), f"输出形状 {hs.shape} != {(B, N, cfg.hidden_size)}"
    assert torch.isfinite(hs).all(), "前向输出含 NaN/Inf"

    loss = hs.float().pow(2).mean()
    loss.backward()

    # 关键新增参数梯度检查（按开关决定应存在哪些参数）
    names = []
    if kw.get('use_rf', True):
        names += ['v_rf.log_dt', 'v_rf.omega', 'v_rf.gain']
    if kw.get('use_lion', True):
        names += ['decay_f', 'decay_b']
    found = {n: False for n in names}
    for pname, p in model.named_parameters():
        for n in names:
            if pname.endswith(n):
                assert p.grad is not None, f"{pname} 无梯度"
                assert torch.isfinite(p.grad).all(), f"{pname} 梯度含 NaN/Inf"
                found[n] = True
    missing = [n for n, ok in found.items() if not ok]
    assert not missing, f"未找到这些参数: {missing}"

    print(f"[OK] {tag:28s} out={tuple(hs.shape)} loss={loss.item():.4f} grads={list(found)}")


if __name__ == '__main__':
    assert torch.cuda.is_available(), "需 GPU（SpikeLinear 内部 .cuda()）"
    run_once("softmax-free LION (默认)", lion_softmax_free=True)
    run_once("softmax 回退 + 衰减偏置", lion_softmax_free=False)
    run_once("仅共振(关 LION)", use_lion=False, lion_softmax_free=False)
    print("\nAll smoke tests passed ✔")
