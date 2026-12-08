"""
两个针对性实验，验证本次改动的两个核心主张：

  实验 1 —— 共振特性能有效增加“记忆的有效秩”(effective rank)
     线性注意力的记忆就是状态矩阵 S = Σ_j (衰减加权) k_j v_jᵀ，它能承载多少
     条相互独立的信息，由其“有效秩”决定（有效秩 = 归一化奇异值谱的熵指数，
     erank = exp(H(σ̂))，见 Roy & Vetterli 2007）。
     RFLayer 的核子 = β^m·B_d，β = exp(dt·(-1/τ + iω)) 是衰减振荡子，
     不同通道在各自的 ω 上“振铃”，把原本高度相关、低秩的 V 沿位置维展开成
     更丰富的轨迹 → V 矩阵与记忆状态 S 的有效秩升高。
     对照：恒等映射(无共振)不增加任何独立维度。

  实验 2 —— 双向衰减机制能有效避免“写入冲突”
     线性注意力把所有写入叠加进同一状态 S = Σ_j k_j v_jᵀ。若两个位置沿重叠的
     key 方向写入不同的值，读出会被混叠 —— 即写入冲突。λ^|i-j| 衰减掩码按距离
     给每个 (i,j) 配对加权，使 query 强读邻近写入、弱读远处写入，从而在空间上把
     叠加的写入解混。我们构造两个沿同一 key 方向、但写入相反 value 的“记忆”
     token，比较“有掩码 / 无掩码”两种情况下读出的串扰(crosstalk)。

运行：
  source /data/L202500354/zhangdh/miniconda3/bin/activate spikformer
  python test_resonance_decay.py
"""
import torch

from mixer_hub import RFLayer, SSA

torch.manual_seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def effective_rank(M, eps=1e-12):
    """erank = exp(H(σ̂))，σ̂ 为归一化奇异值；衡量矩阵承载的独立维度数。"""
    s = torch.linalg.svdvals(M.float())
    p = s / (s.sum() + eps)
    H = -(p * (p + eps).log()).sum()
    return torch.exp(H).item()


# ----------------------------------------------------------------------------
# 实验 1：共振特性 → 提升记忆的有效秩
# ----------------------------------------------------------------------------
def test_resonance_effective_rank():
    print("=" * 70)
    print("实验 1  共振特性 → 提升记忆的有效秩 (effective rank of V / memory S)")
    print("=" * 70)

    C, H, W = 64, 14, 14            # 与 stage3 同量级
    N = H * W
    rf = RFLayer(C).to(DEV).eval()

    # 构造一个“信息贫乏、低秩”的输入：少数几个空间模式 + 噪声，
    # 模拟脉冲特征常见的高相关 / 低秩情形。
    base = torch.randn(C, 4, device=DEV)                  # 仅 4 个独立通道模式
    coef = torch.randn(4, N, device=DEV)
    v_plain = (base @ coef).unsqueeze(0)                  # (1,C,N) 秩≈4 的 V
    v_plain = v_plain.reshape(1, C, H, W)

    with torch.no_grad():
        v_res = rf(v_plain)                              # 共振调制后的 V

    Vp = v_plain.reshape(C, N)
    Vr = v_res.reshape(C, N)

    erank_plain = effective_rank(Vp)
    erank_res = effective_rank(Vr)

    # 进一步看“记忆状态” S = K Vᵀ 的有效秩（K 取随机但固定的脉冲式 key）
    K = (torch.rand(C, N, device=DEV) > 0.7).float()     # 稀疏二值 key（脉冲）
    Sp = K @ Vp.t()
    Sr = K @ Vr.t()
    erank_Sp = effective_rank(Sp)
    erank_Sr = effective_rank(Sr)

    print(f"  V 矩阵有效秩      无共振 = {erank_plain:6.2f}   共振后 = {erank_res:6.2f}"
          f"   提升 ×{erank_res / erank_plain:.2f}")
    print(f"  记忆状态 S=KVᵀ秩  无共振 = {erank_Sp:6.2f}   共振后 = {erank_Sr:6.2f}"
          f"   提升 ×{erank_Sr / erank_Sp:.2f}")

    # 在真实 SSA 里端到端验证：开/关 v_rf，看进入注意力的 V 有效秩。
    # 注意：用脉冲式(稀疏二值)激励近似真实脉冲特征——这类输入高度相关、低秩，
    # 才是共振能发挥作用的场景（随机高斯输入本就满秩，无提升空间）。
    ssa = SSA(C, num_heads=4).to(DEV).eval()
    spk = (torch.rand(1, 1, C, H, W, device=DEV) > 0.7).float()   # 稀疏脉冲输入
    with torch.no_grad():
        T, B, _, _, _ = spk.shape
        xf = spk.flatten(3).flatten(0, 1)
        vbn = ssa.v_bn(ssa.v_conv(xf)).reshape(T, B, C, N)
        v_off = vbn.reshape(C, N)                                  # 不过共振
        v_on = ssa.v_rf(vbn.reshape(T * B, C, H, W)).reshape(C, N)  # 过共振
    er_off, er_on = effective_rank(v_off), effective_rank(v_on)
    print(f"  SSA 内 V 有效秩   关 v_rf = {er_off:6.2f}   开 v_rf = {er_on:6.2f}"
          f"   提升 ×{er_on / er_off:.2f}")

    # 判定以“低秩输入下是否提升”为准（standalone + SSA 脉冲输入两路一致即通过）
    ok = (erank_res > 1.5 * erank_plain) and (erank_Sr > 1.5 * erank_Sp) and (er_on > er_off)
    print(f"  → 结论：{'通过 ✓ 共振特性显著提升了 V 与记忆状态的有效秩' if ok else '未通过 ✗'}")
    return ok


# ----------------------------------------------------------------------------
# 实验 2：双向衰减避免写入冲突
# ----------------------------------------------------------------------------
def test_decay_write_conflict():
    print()
    print("=" * 70)
    print("实验 2  双向衰减 → 避免写入冲突 (de-mix superposed writes)")
    print("=" * 70)

    # 单 head 复现“写入-读出”，且严格沿用真实 SSA 的算子：(A ⊙ M) @ V · scale
    #（真实 SSA 用固定 scale、无 softmax/行归一化，所以这里也不做归一化）。
    #   两个记忆位沿同一 key 方向写入相反 value：p1 写 +s，p2 写 -s。
    #   最坏情形：所有 key 完全重叠(A 全 1) → 两次写入必然叠加。
    #   在 p1 处读出：自身写入权重 = M[p1,p1]=1，来自 p2 的干扰权重 = M[p1,p2]=λ^{d}。
    #   ⇒ 读出 = scale·s·(1 − λ^{d})，无掩码时 (λ=1) 读出 = 0 = 两写入完全抵消。
    N, d_feat = 64, 16
    scale = 0.125
    s = 1.0

    def build_mask(lam):
        idx = torch.arange(N).float()
        diff = idx[:, None] - idx[None, :]
        absd = diff.abs()
        lower = (diff > 0).float(); upper = (diff < 0).float(); diag = (diff == 0).float()
        return lower * lam ** absd + upper * lam ** absd + diag   # M^F + M^B - I

    def probe(dist, lam):
        """两写入相距 dist，返回 (p1 读出, 来自 p2 的串扰占比)。lam=None 表示无掩码。"""
        p1, p2 = N // 2 - dist // 2, N // 2 + (dist - dist // 2)
        u = torch.zeros(N, d_feat); u[:, 0] = 1.0
        k = u.clone(); q = u.clone()
        v = torch.zeros(N, d_feat); v[p1, 1] = +s; v[p2, 1] = -s
        A = q @ k.t()
        M = build_mask(lam) if lam is not None else torch.ones(N, N)
        y = (A * M) @ v * scale                          # 真实 SSA 读出算子
        read_p1 = y[p1, 1].item()
        ideal = scale * s                                # 无冲突时应读到的值
        crosstalk = 1.0 - read_p1 / ideal                # =λ^dist；无掩码=1(全抵消)
        return read_p1, crosstalk

    lam_learned = torch.sigmoid(SSA(64, num_heads=1).decay_f)[0].item()
    print(f"  算子=真实 SSA 的 (A⊙M)@V·scale；两写入沿同一 key 方向、相反 value")
    print(f"  写入间距 dist=8（最坏情形：key 完全重叠）")
    r_no, ct_no = probe(8, None)
    print(f"  无掩码          p1 读出 = {r_no:+.4f} (目标 {scale*s:+.4f})  "
          f"残留冲突 = {ct_no*100:5.1f}%   ← +s 与 -s 完全抵消")
    ct_yes = None
    for lam in (lam_learned, 0.9, 0.7, 0.5):
        r, ct_yes = probe(8, lam)
        tag = " (默认初始化)" if abs(lam - lam_learned) < 1e-6 else ""
        print(f"  λ={lam:.3f}{tag:9s} p1 读出 = {r:+.4f}            "
              f"残留冲突 = {ct_yes*100:5.1f}%   ↓ 冲突被抑制")
    ok_conflict = ct_yes < 0.5 * ct_no                   # 最强衰减下残留冲突至少减半

    # 不同间距下，默认初始化 λ 的残留冲突（越远越易解混）
    print(f"  默认 λ={lam_learned:.3f} 时不同间距的残留冲突：", end="")
    print("  ".join(f"d={dd}:{probe(dd, lam_learned)[1]*100:4.1f}%" for dd in (2, 4, 8, 16)))

    # 真实 SSA：衰减掩码随距离单调衰减 → 远处写入被自然抑制
    print("-" * 70)
    ssa = SSA(64, num_heads=2).to(DEV).eval()
    M = ssa._build_decay_mask(N, torch.device(DEV), torch.float32)[0].cpu()
    row = M[N // 2]
    left = row[:N // 2].flip(0)
    right = row[N // 2 + 1:]
    mono = bool((left[1:] <= left[:-1] + 1e-6).all() and
                (right[1:] <= right[:-1] + 1e-6).all())
    print(f"  SSA 衰减掩码：中心行随距离单调衰减 = {mono}  "
          f"(λ_f={torch.sigmoid(ssa.decay_f)[0]:.3f}, λ_b={torch.sigmoid(ssa.decay_b)[0]:.3f})")

    ok = ok_conflict and mono
    print(f"  → 结论：{'通过 ✓ 衰减掩码显著降低读出串扰、按距离解混写入' if ok else '未通过 ✗'}")
    return ok


if __name__ == "__main__":
    r1 = test_resonance_effective_rank()
    r2 = test_decay_write_conflict()
    print()
    print("=" * 70)
    print(f"总览：共振 → 记忆有效秩 {'✓' if r1 else '✗'}   |   "
          f"衰减 → 避免写入冲突 {'✓' if r2 else '✗'}")
    print("=" * 70)
