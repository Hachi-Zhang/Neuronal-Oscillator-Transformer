"""version1 诊断探针（方案C）：快速验证注意力改动是否有效、softmax-free 是否有正向信号。

环境：source /data/L202500354/zhangdh/miniconda3/bin/activate spikelm （需 GPU）
用法：python diag_attn.py

两部分：
  Part 1 — Head 尺度诊断：hook GroupNorm 的输入/输出，对比每个 head 归一化前后的 RMS，
           并对应该 head 的衰减 λ=sigmoid(decay_f)。预期：归一化前 RMS 随 λ 增大而变大
           （λ→1 的 head 行和≈N，尺度失衡），归一化后各 head RMS 被拉平到≈1（变异系数骤降）。
           => 直接证明 RetNet 式 headwise GroupNorm 治好了 head 间尺度失衡。
  Part 2 — 收敛探针：同一份真实文本 MLM batch，相同 seed 喂三个变体各 200 步，对比 MLM loss。
           => 验证三者都稳定优化、softmax-free 不比 softmax baseline 差。
           注意：这是"过拟合小 batch"的优化探针，只看收敛稳定性/速度，不代表最终语言任务精度。
"""
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.models.bert.configuration_bert import BertConfig
from spike_bert import BertModel, SpikeBertForPreTraining
from spikingjelly.clock_driven import functional


def make_config(use_rf=True, use_lion=True, lion_softmax_free=True, n_layers=2):
    cfg = BertConfig(
        hidden_size=768, num_hidden_layers=n_layers, num_attention_heads=12,
        intermediate_size=3072, max_position_embeddings=512, vocab_size=30522,
    )
    cfg.weight_bits = 32
    cfg.input_bits = 2
    cfg.clip_init_val = 2.5
    cfg.weight_layerwise = True
    cfg.input_layerwise = True
    cfg.quantize_act = True
    cfg.clip_val = 1.0
    cfg.T = 4
    cfg.is_decoder = False
    cfg.hidden_act = 'relu'
    cfg.use_rf = use_rf
    cfg.use_lion = use_lion
    cfg.lion_softmax_free = lion_softmax_free
    return cfg


def seed_all(s=42):
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ============================ Part 1：Head 尺度诊断 ============================
@torch.no_grad()
def diagnose_head_scale():
    print("=" * 78)
    print("Part 1 — Head 尺度诊断（softmax-free + headwise GroupNorm）")
    print("=" * 78)
    seed_all()
    cfg = make_config(use_rf=True, use_lion=True, lion_softmax_free=True)
    model = BertModel(cfg, add_pooling_layer=False).cuda().eval()

    attn0 = model.encoder.layer[0].attention.self
    cap = {}

    def hook(_m, inp, out):
        cap['in'] = inp[0].detach().float()    # GroupNorm 前 [(T·B·N), h·d]
        cap['out'] = out.detach().float()      # GroupNorm 后

    h = attn0.head_norm.register_forward_hook(hook)

    B, N = 8, 64
    ids = torch.randint(0, cfg.vocab_size, (B, N), device='cuda')
    mask = torch.ones(B, N, device='cuda')
    model(input_ids=ids, attention_mask=mask)
    h.remove()

    hnum = cfg.num_attention_heads
    d = cfg.hidden_size // hnum
    pre = cap['in'].reshape(-1, hnum, d)
    post = cap['out'].reshape(-1, hnum, d)
    rms_pre = pre.pow(2).mean(-1).sqrt().mean(0)     # [h] 每 head 平均 RMS
    rms_post = post.pow(2).mean(-1).sqrt().mean(0)
    lam_f = torch.sigmoid(attn0.decay_f.float())     # [h]

    order = torch.argsort(lam_f)                     # 按 λ 升序展示相关性
    print(f"\n{'head':>4} {'λ_f':>7} {'RMS(norm前)':>12} {'RMS(norm后)':>12}")
    for i in order.tolist():
        print(f"{i:>4} {lam_f[i]:>7.3f} {rms_pre[i]:>12.4f} {rms_post[i]:>12.4f}")

    def cv(x):  # 变异系数 std/mean，衡量 head 间失衡程度
        return (x.std() / (x.mean() + 1e-9)).item()

    print(f"\n跨 head 变异系数 CV：  norm前 = {cv(rms_pre):.3f}   norm后 = {cv(rms_post):.3f}")
    print(f"跨 head RMS 极差比：   norm前 = {(rms_pre.max()/rms_pre.min()):.2f}×  "
          f"norm后 = {(rms_post.max()/rms_post.min()):.2f}×")
    corr = torch.corrcoef(torch.stack([lam_f, rms_pre]))[0, 1]
    print(f"λ_f 与 norm前 RMS 的相关系数 = {corr:.3f}  (>0 说明 λ 越大尺度越大，印证理论)")
    print("\n判读：norm后 CV 应显著小于 norm前、且各 head RMS≈1 => GroupNorm 已拉平 head 间尺度失衡。")


# ============================ Part 2：收敛探针 ============================
def build_mlm_batch(tokenizer, device, seed=42, mlm_prob=0.15, max_len=64):
    texts = [
        "the quick brown fox jumps over the lazy dog near the river bank.",
        "spiking neural networks encode information using discrete temporal events.",
        "attention mechanisms let models weigh the relevance of different tokens.",
        "resonate and fire neurons introduce oscillatory long range dynamics.",
        "bidirectional decay provides an explicit relative position prior for retention.",
        "quantizing activations to ternary spikes reduces energy on neuromorphic chips.",
        "the transformer architecture replaced recurrence with self attention layers.",
        "group normalization stabilizes the scale of each attention head output.",
        "language models learn contextual representations from large text corpora.",
        "linear attention avoids the quadratic cost of the softmax operation.",
        "masked language modeling predicts hidden tokens from surrounding context.",
        "energy efficiency is a central motivation for spike driven computation.",
        "a well normalized network trains faster and more stably than an unnormalized one.",
        "the frequency domain kernel modulates value features along the sequence axis.",
        "different heads specialize in short range and long range dependencies.",
        "pretraining then finetuning is the standard recipe for language understanding.",
    ]
    enc = tokenizer(texts, padding='max_length', truncation=True,
                    max_length=max_len, return_tensors='pt')
    ids = enc['input_ids'].to(device)
    attn = enc['attention_mask'].to(device)

    g = torch.Generator(device='cpu').manual_seed(seed)
    special = torch.zeros_like(ids, dtype=torch.bool)
    for tid in [tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id]:
        special |= (ids.cpu() == tid)
    probs = torch.full(ids.shape, mlm_prob)
    masked = (torch.bernoulli(probs, generator=g).bool()) & (~special)
    masked = masked.to(device)
    labels = ids.clone()
    labels[~masked] = -100
    ids = ids.clone()
    ids[masked] = tokenizer.mask_token_id
    return ids, attn, labels


def train_variant(name, cfg_kw, ids, attn, labels, vocab, steps=200, lr=2e-4):
    seed_all()
    cfg = make_config(**cfg_kw)
    model = SpikeBertForPreTraining(cfg).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    curve = []
    for step in range(steps):
        out = model(input_ids=ids, attention_mask=attn)      # 不传 labels → 自己算纯 MLM loss（去掉 NSP 噪声）
        logits = out.prediction_logits
        loss = F.cross_entropy(logits.reshape(-1, vocab), labels.reshape(-1), ignore_index=-100)
        loss.backward()
        opt.step()
        functional.reset_net(model)
        opt.zero_grad()
        if step % 20 == 0 or step == steps - 1:
            curve.append((step, loss.item()))
    return curve


def diagnose_convergence():
    print("\n" + "=" * 78)
    print("Part 2 — 收敛探针（同一 MLM batch 过拟合，三变体对比 MLM loss）")
    print("=" * 78)
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    ids, attn, labels = build_mlm_batch(tok, 'cuda')
    n_masked = (labels != -100).sum().item()
    print(f"batch: {ids.shape[0]}句 × {ids.shape[1]}token，被 mask 的预测位 = {n_masked}\n")

    variants = {
        "Baseline(softmax)": dict(use_rf=False, use_lion=False, lion_softmax_free=False),
        "softmax+LION+RF":   dict(use_rf=True,  use_lion=True,  lion_softmax_free=False),
        "Ours(softmax-free)": dict(use_rf=True, use_lion=True,  lion_softmax_free=True),
    }
    results = {}
    for name, kw in variants.items():
        results[name] = train_variant(name, kw, ids, attn, labels, vocab=30522)
        print(f"[done] {name}")

    steps = [s for s, _ in next(iter(results.values()))]
    print(f"\n{'step':>6}", end="")
    for name in variants:
        print(f" {name:>20}", end="")
    print()
    for i, s in enumerate(steps):
        print(f"{s:>6}", end="")
        for name in variants:
            print(f" {results[name][i][1]:>20.4f}", end="")
        print()

    print("\n判读：")
    print("  • 三条曲线都应单调下降、不发散 => 数值稳定。")
    print("  • Ours 的末端 loss 若 ≲ Baseline，说明 softmax-free 在优化能力上不吃亏。")
    print("  • 这是过拟合探针，只看收敛趋势；最终精度需 GLUE/预训练实验（方案 A/B）。")


if __name__ == '__main__':
    assert torch.cuda.is_available(), "需 GPU"
    diagnose_head_scale()
    diagnose_convergence()
    print("\n诊断完成 ✔")
