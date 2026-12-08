import torch
import torch.nn as nn
from spikingjelly.clock_driven.neuron import MultiStepLIFNode
from timm.models.layers import to_2tuple, trunc_normal_, DropPath
from timm.models.registry import register_model
from timm.models.vision_transformer import _cfg
import torch.nn.functional as F
from functools import partial
import math

__all__ = ['Spikingformer']


class RFLayer(nn.Module):
    """Resonator/振荡核子层 — 对 K、V 做长程频域调制。"""
    def __init__(self, dim, dt_min=0.01, dt_max=0.03,
                 omega_min=5.0, omega_max=60.0, tau_init=2.0, output='magnitude'):
        super().__init__()
        self.dim = dim
        self.output_mode = output
        log_dt = torch.rand(dim) * (math.log(dt_max) - math.log(dt_min)) \
                 + math.log(dt_min)
        self.log_dt = nn.Parameter(log_dt)
        log_tau = torch.log(torch.full((dim,), float(tau_init)))
        self.log_tau = nn.Parameter(log_tau)   # 注意：forward 里直接用

        log_omega = torch.rand(dim) * (math.log(omega_max) - math.log(omega_min)) \
                    + math.log(omega_min)
        self.omega = nn.Parameter(log_omega)   # 注意：forward 里直接用

        # 可学习逐通道增益：RF 核做了 L2 归一化会压低幅度，用 gain 让网络自行把幅度
        # 拉回 LIF 发放区间，不必完全依赖后面的 BN 兜底（更稳、防熄火）。初始=1。
        self.gain = nn.Parameter(torch.ones(dim))

    def _compute_kernel(self, N, device):
        dt = torch.exp(self.log_dt)
        tau = torch.exp(self.log_tau)
        omega = torch.exp(self.omega)
        A = (-1.0 / tau).to(torch.complex64) + 1j * omega.to(torch.complex64)
        dtA = A * dt.to(torch.complex64)
        beta = torch.exp(dtA)
        small = dtA.abs() < 1e-4
        B_d_normal = (beta - 1.0) / A
        B_d_taylor = dt.to(torch.complex64) * (1.0 + dtA * (0.5 + dtA / 6.0))
        B_d = torch.where(small, B_d_taylor, B_d_normal)
        m = torch.arange(N, device=device, dtype=torch.float32)
        log_beta = torch.log(beta + 1e-12)
        log_kernel = m.unsqueeze(0) * log_beta.unsqueeze(1)
        kernel = torch.exp(log_kernel) * B_d.unsqueeze(1)
        kernel = kernel / (kernel.abs().pow(2).sum(-1, keepdim=True).sqrt() + 1e-6)
        return kernel.real

    def forward(self, x):
        B, C, N = x.shape
        in_dtype = x.dtype
        x = x.float()                                     # (B, C, N) 序列；FFT 需 float32（兼容 AMP）
        device = x.device
        assert C == self.dim, f"输入通道 {C} 与 dim {self.dim} 不一致"
        kernel = self._compute_kernel(N, device)          # (C, N) 实数
        L = 2 * N

        kernel_fft = torch.fft.rfft(kernel, n=L, dim=-1)  # (C, N+1)
        x_fft = torch.fft.rfft(x, n=L, dim=-1)            # (B, C, N+1)
        y = torch.fft.irfft(kernel_fft.unsqueeze(0) * x_fft, n=L, dim=-1)[..., :N]
        y = y * self.gain.to(y.dtype).view(1, C, 1)       # 逐通道增益
        return y.reshape(B, C, N).to(in_dtype).contiguous()


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.mlp1_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')
        self.mlp1_conv = nn.Conv2d(in_features, hidden_features, kernel_size=1, stride=1)
        self.mlp1_bn = nn.BatchNorm2d(hidden_features)

        self.mlp2_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')
        self.mlp2_conv = nn.Conv2d(hidden_features, out_features, kernel_size=1, stride=1)
        self.mlp2_bn = nn.BatchNorm2d(out_features)

        self.c_hidden = hidden_features
        self.c_output = out_features

    def forward(self, x):
        T,B,C,H,W = x.shape

        x = self.mlp1_lif(x)
        x = self.mlp1_conv(x.flatten(0,1))
        x = self.mlp1_bn(x).reshape(T,B,self.c_hidden,H,W).contiguous()

        x = self.mlp2_lif(x)
        x = self.mlp2_conv(x.flatten(0,1))
        x = self.mlp2_bn(x).reshape(T,B,C,H,W).contiguous()

        return x


class SpikingSelfAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        self.scale = 0.125
        self.proj_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')
        self.q_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1,bias=False)
        self.q_bn = nn.BatchNorm1d(dim)
        self.q_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.k_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1,bias=False)
        self.k_bn = nn.BatchNorm1d(dim)
        self.k_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.v_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1,bias=False)
        self.v_rf = RFLayer(dim)                                   # RFLayer：对 V 做长程频域调制
        self.v_bn = nn.BatchNorm1d(dim)
        self.v_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')
        self.attn_lif = MultiStepLIFNode(tau=2.0, v_threshold=0.5, detach_reset=True, backend='cupy')

        self.proj_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1)
        self.proj_bn = nn.BatchNorm1d(dim)

        # --- 双向衰减（LION-D 风格）：每个 head 一个、正反向独立、与输入无关 ---
        # λ = sigmoid(a) 保证 0<λ<1（KMS 稳定）。RetNet 式分散初始化，但起点更低：
        # head0 λ≈0.82（强衰减、解写入冲突），逐 head 趋近 1（长程记忆），跨头多样。
        gamma = 1.0 - 2.0 ** (-2.5 - torch.arange(num_heads, dtype=torch.float32))
        a_init = torch.log(gamma / (1.0 - gamma))            # logit(γ)
        self.decay_f = nn.Parameter(a_init.clone())          # 正向（严格下三角）衰减
        self.decay_b = nn.Parameter(a_init.clone())          # 反向（严格上三角）衰减

    def _build_decay_mask(self, N, device, dtype):
        # LION 论文 Eq.(13): M = M^F + M^B - I（对角线只叠加一次）
        # M_ij = λ_f^{i-j} (i>j, 下三角/正向) + λ_b^{j-i} (i<j, 上三角/反向) + 1 (i=j)
        idx = torch.arange(N, device=device, dtype=torch.float32)
        diff = idx[:, None] - idx[None, :]                   # (N,N): >0 下三角, <0 上三角
        absd = diff.abs()
        lam_f = torch.sigmoid(self.decay_f.float()).view(-1, 1, 1)   # (h,1,1)
        lam_b = torch.sigmoid(self.decay_b.float()).view(-1, 1, 1)
        lower = (diff > 0).float()                           # 严格下三角（正向）
        upper = (diff < 0).float()                           # 严格上三角（反向）
        diag  = (diff == 0).float()                          # 对角线（只叠加一次）
        M = lower * lam_f ** absd + upper * lam_b ** absd + diag      # (h,N,N)
        return M.to(dtype)

    def forward(self, x):
        T,B,C,H,W = x.shape

        x = self.proj_lif(x)

        x = x.flatten(3)
        T, B, C, N = x.shape
        x_for_qkv = x.flatten(0, 1)
        q_conv_out = self.q_conv(x_for_qkv)
        q_conv_out = self.q_bn(q_conv_out).reshape(T,B,C,N).contiguous()
        # q_conv_out = self.q_lif(q_conv_out)
        q = q_conv_out.transpose(-1, -2).reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        k_conv_out = self.k_conv(x_for_qkv)
        k_conv_out = self.k_bn(k_conv_out).reshape(T,B,C,N).contiguous()
        k_conv_out = self.k_lif(k_conv_out)
        k = k_conv_out.transpose(-1, -2).reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        v_conv_out = self.v_conv(x_for_qkv)                  # (T*B, C, N) 膜电位
        v_conv_out = self.v_rf(v_conv_out)                   # RFLayer：长程频域调制
        v_conv_out = self.v_bn(v_conv_out).reshape(T,B,C,N).contiguous()
        v_conv_out = self.v_lif(v_conv_out)
        v = v_conv_out.transpose(-1, -2).reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        # 双向衰减的完整线性注意力：Y = SCALE((Q Kᵀ ⊙ M) V)
        # M 与输入无关，保持脉冲驱动；直接用 N×N 全注意力（无需 chunkwise）
        attn = q @ k.transpose(-2, -1)                       # (T,B,h,N,N)
        M = self._build_decay_mask(N, attn.device, attn.dtype)   # (h,N,N)
        attn = attn * M                                      # 广播到 (T,B,h,N,N)
        x = (attn @ v) * self.scale                          # (T,B,h,N,d)

        x = x.transpose(3, 4).reshape(T, B, C, N).contiguous()
        x = self.attn_lif(x)
        x = x.flatten(0,1)
        x = self.proj_bn(self.proj_conv(x)).reshape(T,B,C,H,W)

        return x

class SpikingTransformer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, sr_ratio=1):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = SpikingSelfAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                              attn_drop=attn_drop, proj_drop=drop, sr_ratio=sr_ratio)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)

    def forward(self, x):
        x = x + self.attn(x)
        x = x + self.mlp(x)

        return x


class SpikingTokenizer(nn.Module):
    def __init__(self, img_size_h=128, img_size_w=128, patch_size=4, in_channels=2, embed_dims=256):
        super().__init__()
        self.image_size = [img_size_h, img_size_w]
        patch_size = to_2tuple(patch_size)
        self.patch_size = patch_size
        self.C = in_channels
        self.H, self.W = self.image_size[0] // patch_size[0], self.image_size[1] // patch_size[1]
        self.num_patches = self.H * self.W
        self.proj_conv = nn.Conv2d(in_channels, embed_dims//8, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj_bn = nn.BatchNorm2d(embed_dims//8)

        self.proj1_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')
        self.maxpool1 = torch.nn.MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)
        self.proj1_conv = nn.Conv2d(embed_dims//8, embed_dims//4, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj1_bn = nn.BatchNorm2d(embed_dims//4)

        self.proj2_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')
        self.maxpool2 = torch.nn.MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)
        self.proj2_conv = nn.Conv2d(embed_dims//4, embed_dims//2, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj2_bn = nn.BatchNorm2d(embed_dims//2)

        self.proj3_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')
        self.maxpool3 = torch.nn.MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)
        self.proj3_conv = nn.Conv2d(embed_dims//2, embed_dims, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj3_bn = nn.BatchNorm2d(embed_dims)

        self.proj4_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')
        self.maxpool4 = torch.nn.MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)
        self.proj4_conv = nn.Conv2d(embed_dims, embed_dims, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj4_bn = nn.BatchNorm2d(embed_dims)

    def forward(self, x):
        T, B, C, H, W = x.shape
        x = self.proj_conv(x.flatten(0, 1))
        x = self.proj_bn(x).reshape(T, B, -1, H, W).contiguous()

        x = self.proj1_lif(x).flatten(0,1).contiguous()
        x = self.maxpool1(x)
        x = self.proj1_conv(x)
        x = self.proj1_bn(x).reshape(T, B, -1, H//2, W//2).contiguous()

        x = self.proj2_lif(x).flatten(0, 1).contiguous()
        x = self.maxpool2(x)
        x = self.proj2_conv(x)
        x = self.proj2_bn(x).reshape(T, B, -1, H//4, W//4).contiguous()

        x = self.proj3_lif(x).flatten(0, 1).contiguous()
        x = self.maxpool3(x)
        x = self.proj3_conv(x)
        x = self.proj3_bn(x).reshape(T, B, -1, H//8, W//8).contiguous()

        x = self.proj4_lif(x).flatten(0, 1).contiguous()
        x = self.maxpool4(x)
        x = self.proj4_conv(x)
        x = self.proj4_bn(x).reshape(T, B, -1, H//16, W//16).contiguous()

        H, W = H // self.patch_size[0], W // self.patch_size[1]
        return x, (H, W)

class vit_snn(nn.Module):
    def __init__(self,
                 img_size_h=128, img_size_w=128, patch_size=16, in_channels=2, num_classes=11,
                 embed_dims=[64, 128, 256], num_heads=[1, 2, 4], mlp_ratios=[4, 4, 4], qkv_bias=False, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., norm_layer=nn.LayerNorm,
                 depths=[6, 8, 6], sr_ratios=[8, 4, 2], T = 4, pretrained_cfg= None
                 ):
        super().__init__()
        self.num_classes = num_classes
        self.depths = depths
        self.T = T

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depths)]  # stochastic depth decay rule

        patch_embed = SpikingTokenizer(img_size_h=img_size_h,
                                 img_size_w=img_size_w,
                                 patch_size=patch_size,
                                 in_channels=in_channels,
                                 embed_dims=embed_dims)

        block = nn.ModuleList([SpikingTransformer(
            dim=embed_dims, num_heads=num_heads, mlp_ratio=mlp_ratios, qkv_bias=qkv_bias,
            qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[j],
            norm_layer=norm_layer, sr_ratio=sr_ratios)
            for j in range(depths)])

        setattr(self, f"patch_embed", patch_embed)
        setattr(self, f"block", block)

        # classification head
        self.head = nn.Linear(embed_dims, num_classes) if num_classes > 0 else nn.Identity()
        self.apply(self._init_weights)

    @torch.jit.ignore
    def _get_pos_embed(self, pos_embed, patch_embed, H, W):
        if H * W == self.patch_embed1.num_patches:
            return pos_embed
        else:
            return F.interpolate(
                pos_embed.reshape(1, patch_embed.H, patch_embed.W, -1).permute(0, 3, 1, 2),
                size=(H, W), mode="bilinear").reshape(1, -1, H * W).permute(0, 2, 1)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):

        block = getattr(self, f"block")
        patch_embed = getattr(self, f"patch_embed")

        x, (H, W) = patch_embed(x)
        attn = None
        for blk in block:
            x = blk(x)
        return x.flatten(3).mean(3)

    def forward(self, x):
        x = (x.unsqueeze(0)).repeat(self.T, 1, 1, 1, 1)
        x = self.forward_features(x)
        x = self.head(x.mean(0))
        return x


@register_model
def Spikingformer(pretrained=False, **kwargs):
    model = vit_snn(
        **kwargs
    )
    model.default_cfg = _cfg()
    return model

from timm.models import create_model

if __name__ == '__main__':
    x = torch.randn(2, 3, 224, 224).cuda()
    model = create_model(
        'Spikingformer',
        img_size_h=224, img_size_w=224,
        patch_size=16, embed_dims=512, num_heads=8, mlp_ratios=4,
        in_channels=3, num_classes=1000, qkv_bias=False,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), depths=8, sr_ratios=1,
        T = 4
    ).cuda()

    model.eval()
    y = model(x)
    print(y.shape)
    print('Test Good!')
