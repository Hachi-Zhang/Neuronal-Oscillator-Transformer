import torch
import torchinfo
import torch.nn as nn
from timm.models.layers import to_2tuple, trunc_normal_, DropPath
from timm.models.registry import register_model
from timm.models.vision_transformer import _cfg
from einops.layers.torch import Rearrange
import torch.nn.functional as F
from functools import partial
import math
import os

# =============================================================================
# 消融组件说明（version2）
# -----------------------------------------------------------------------------
# 本文件在 baseline 的 MS_Attention_linear 之上，把三个可独立开关的组件抽出来，
# 方便做消融实验（ablation）。三个组件相互正交，可任意组合：
#
#   1. RFLayer  (use_rf)     —— 谐振/Resonate-and-Fire 核，作用在 V 分支上，
#                               对 V 沿 token(序列)维做长程频域调制。
#   2. TokenLIF (use_lif)    —— 漏电积分-发放(LIF)神经元，在 token 维度上加衰减
#                               机制；作为 V 分支 spike 神经元的 LIF 版替换。
#   3. BiMask   (use_bimask) —— LION 方式的双向衰减掩码，作用在注意力打分矩阵
#                               A=q·kᵀ 上。
#
# 消融网格（均为 _s / 5.1M 规模）：
#   baseline      : rf=0 lif=0 bimask=0
#   + RF Layer    : rf=1 lif=0 bimask=0
#   + LIF Layer   : rf=0 lif=1 bimask=0
#   + BiMask      : rf=0 lif=0 bimask=1
#   + LIF-BiMask  : rf=0 lif=1 bimask=1
#   Ours (全量)   : rf=1 lif=0 bimask=1   (= version1)
# =============================================================================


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
        B, C, H, W = x.shape
        N = H * W
        x = x.flatten(2)  # (B, C, N)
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
        return y.reshape(B, C, H, W).to(in_dtype).contiguous()  # 还原 4D 供后续 BN2d/Conv2d


class Quant(torch.autograd.Function):
    @staticmethod
    @torch.cuda.amp.custom_fwd
    def forward(ctx, i, min_value, max_value):
        ctx.min = min_value
        ctx.max = max_value
        ctx.save_for_backward(i)
        return torch.round(torch.clamp(i, min=min_value, max=max_value))

    @staticmethod
    @torch.cuda.amp.custom_fwd
    def backward(ctx, grad_output):
        grad_input = grad_output.clone()
        i, = ctx.saved_tensors
        grad_input[i < ctx.min] = 0
        grad_input[i > ctx.max] = 0
        return grad_input, None, None

class MultiSpike(nn.Module):
    def __init__(
        self,
        min_value=0,
        max_value=4,
        Norm=None,
        ):
        super().__init__()
        if Norm == None:
            self.Norm = max_value
        else:
            self.Norm = Norm
        self.min_value = min_value
        self.max_value = max_value

    @staticmethod
    def spike_function(x, min_value, max_value):
        return Quant.apply(x, min_value, max_value)

    def __repr__(self):
        return f"MultiSpike(Max_Value={self.max_value}, Min_Value={self.min_value}, Norm={self.Norm})"

    def forward(self, x): # B C H W
        return self.spike_function(x, min_value=self.min_value, max_value=self.max_value) / (self.Norm)


class TokenLIF(nn.Module):
    """token(序列)维度上的漏电积分-发放(Leaky Integrate-and-Fire)神经元。

    把 N=H*W 当作时间轴，逐通道可学习衰减 λ_c ∈ (0,1)：
        u[n] = λ_c · u[n-1] + (1 - λ_c) · x[n]        (归一化漏电积分，稳定幅值)
    再由 MultiSpike 发放。相比普通 MultiSpike(无记忆、类 IF)，本模块在 token 维度
    上引入了跨位置的衰减记忆(leaky memory)，是其 LIF 版替换。与作用在打分矩阵上的
    BiMask 完全正交。

    输入/输出均为 (B, C, H, W)，可无缝替换 V 分支的 spike 神经元。
    """

    def __init__(self, dim, decay_init=0.9):
        super().__init__()
        self.dim = dim
        # 用 logit 存储衰减，sigmoid(param) 保证 λ∈(0,1)；初值 sigmoid(a)=decay_init
        a = math.log(decay_init / (1.0 - decay_init))
        self.decay = nn.Parameter(torch.full((dim,), float(a)))
        self.spike = MultiSpike()

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        in_dtype = x.dtype
        x = x.flatten(2).float()                      # (B, C, N)，float32 保证扫描数值稳定
        lam = torch.sigmoid(self.decay.float()).view(1, C)   # (1, C)
        one_m = 1.0 - lam                             # 输入门 (1-λ)
        u = torch.zeros(B, C, device=x.device, dtype=x.dtype)
        outs = []
        for n in range(N):                            # 沿 token 维做漏电积分
            u = lam * u + one_m * x[:, :, n]
            outs.append(u)
        u = torch.stack(outs, dim=2)                  # (B, C, N)
        u = u.reshape(B, C, H, W).to(in_dtype)
        return self.spike(u)                          # 发放


class BNAndPadLayer(nn.Module):
    def __init__(
        self,
        pad_pixels,
        num_features,
        eps=1e-5,
        momentum=0.1,
        affine=True,
        track_running_stats=True,
    ):
        super(BNAndPadLayer, self).__init__()
        self.bn = nn.BatchNorm2d(
            num_features, eps, momentum, affine, track_running_stats
        )
        self.pad_pixels = pad_pixels

    def forward(self, input):
        output = self.bn(input)
        if self.pad_pixels > 0:
            if self.bn.affine:
                pad_values = (
                    self.bn.bias.detach()
                    - self.bn.running_mean
                    * self.bn.weight.detach()
                    / torch.sqrt(self.bn.running_var + self.bn.eps)
                )
            else:
                pad_values = -self.bn.running_mean / torch.sqrt(
                    self.bn.running_var + self.bn.eps
                )
            output = F.pad(output, [self.pad_pixels] * 4)
            pad_values = pad_values.view(1, -1, 1, 1)
            output[:, :, 0 : self.pad_pixels, :] = pad_values
            output[:, :, -self.pad_pixels :, :] = pad_values
            output[:, :, :, 0 : self.pad_pixels] = pad_values
            output[:, :, :, -self.pad_pixels :] = pad_values
        return output

    @property
    def weight(self):
        return self.bn.weight

    @property
    def bias(self):
        return self.bn.bias

    @property
    def running_mean(self):
        return self.bn.running_mean

    @property
    def running_var(self):
        return self.bn.running_var

    @property
    def eps(self):
        return self.bn.eps

class RepConv(nn.Module):
    def __init__(
        self,
        in_channel,
        out_channel,
        bias=False,
    ):
        super().__init__()
        # hidden_channel = in_channel
        conv1x1 = nn.Conv2d(in_channel, in_channel, 1, 1, 0, bias=False, groups=1)
        bn = BNAndPadLayer(pad_pixels=1, num_features=in_channel)
        conv3x3 = nn.Sequential(
            nn.Conv2d(in_channel, in_channel, 3, 1, 0, groups=in_channel, bias=False),
            nn.Conv2d(in_channel, out_channel, 1, 1, 0, groups=1, bias=False),
            nn.BatchNorm2d(out_channel),
        )

        self.body = nn.Sequential(conv1x1, bn, conv3x3)

    def forward(self, x):
        return self.body(x)

class SepConv(nn.Module):
    r"""
    Inverted separable convolution from MobileNetV2: https://arxiv.org/abs/1801.04381.
    """

    def __init__(
        self,
        dim,
        expansion_ratio=2,
        act2_layer=nn.Identity,
        bias=False,
        kernel_size=7,
        padding=3,
    ):
        super().__init__()
        med_channels = int(expansion_ratio * dim)
        self.spike1 = MultiSpike()
        self.pwconv1 = nn.Conv2d(dim, med_channels, kernel_size=1, stride=1, bias=bias)
        self.bn1 = nn.BatchNorm2d(med_channels)
        self.spike2 = MultiSpike()
        self.dwconv = nn.Conv2d(
            med_channels,
            med_channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=med_channels,
            bias=bias,
        )  # depthwise conv
        self.pwconv2 = nn.Conv2d(med_channels, dim, kernel_size=1, stride=1, bias=bias)
        self.bn2 = nn.BatchNorm2d(dim)

    def forward(self, x):

        x = self.spike1(x)

        x = self.bn1(self.pwconv1(x))

        x = self.spike2(x)

        x = self.dwconv(x)
        x = self.bn2(self.pwconv2(x))
        return x

class SepConv_Spike(nn.Module):
    r"""
    Inverted separable convolution from MobileNetV2: https://arxiv.org/abs/1801.04381.
    """

    def __init__(
        self,
        dim,
        expansion_ratio=2,
        act2_layer=nn.Identity,
        bias=False,
        kernel_size=7,
        padding=3,
    ):
        super().__init__()
        med_channels = int(expansion_ratio * dim)
        self.spike1 = MultiSpike()
        self.pwconv1 = nn.Sequential(
            nn.Conv2d(dim, med_channels, kernel_size=1, stride=1, bias=bias),
            nn.BatchNorm2d(med_channels)
            )
        self.spike2 = MultiSpike()
        self.dwconv = nn.Sequential(
            nn.Conv2d(med_channels, med_channels, kernel_size=kernel_size, padding=padding, groups=med_channels, bias=bias),
            nn.BatchNorm2d(med_channels)
        )
        self.spike3 = MultiSpike()
        self.pwconv2 = nn.Sequential(
            nn.Conv2d(med_channels, dim, kernel_size=1, stride=1, bias=bias),
            nn.BatchNorm2d(dim)
        )

    def forward(self, x):

        x = self.spike1(x)

        x = self.pwconv1(x)

        x = self.spike2(x)

        x = self.dwconv(x)

        x = self.spike3(x)

        x = self.pwconv2(x)
        return x



class MS_ConvBlock(nn.Module):
    def __init__(
        self,
        dim,
        mlp_ratio=4.0,
    ):
        super().__init__()

        self.Conv = SepConv(dim=dim)

        self.mlp_ratio = mlp_ratio

        self.spike1 = MultiSpike()
        self.conv1 = nn.Conv2d(
            dim, dim * mlp_ratio, kernel_size=3, padding=1, groups=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(dim * mlp_ratio)  # 这里可以进行改进
        self.spike2 = MultiSpike()
        self.conv2 = nn.Conv2d(
            dim * mlp_ratio, dim, kernel_size=3, padding=1, groups=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(dim)  # 这里可以进行改进

    def forward(self, x):
        B, C, H, W = x.shape

        x = self.Conv(x) + x
        x_feat = x
        x = self.spike1(x)
        x = self.bn1(self.conv1(x)).reshape(B, self.mlp_ratio * C, H, W)
        x = self.spike2(x)
        x = self.bn2(self.conv2(x)).reshape(B, C, H, W)
        x = x_feat + x

        return x

class MS_ConvBlock_spike_SepConv(nn.Module):
    def __init__(
        self,
        dim,
        mlp_ratio=4.0,
    ):
        super().__init__()

        self.Conv = SepConv_Spike(dim=dim)

        self.mlp_ratio = mlp_ratio

        self.spike1 = MultiSpike()
        self.conv1 = nn.Conv2d(
            dim, dim * mlp_ratio, kernel_size=3, padding=1, groups=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(dim * mlp_ratio)
        self.spike2 = MultiSpike()
        self.conv2 = nn.Conv2d(
            dim * mlp_ratio, dim, kernel_size=3, padding=1, groups=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(dim)

    def forward(self, x):
        B, C, H, W = x.shape

        x = self.Conv(x) + x
        x_feat = x
        x = self.spike1(x)
        x = self.bn1(self.conv1(x)).reshape(B, self.mlp_ratio * C, H, W)
        x = self.spike2(x)
        x = self.bn2(self.conv2(x)).reshape(B, C, H, W)
        x = x_feat + x

        return x

class MS_MLP(nn.Module):
    def __init__(
        self, in_features, hidden_features=None, out_features=None, drop=0.0, layer=0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1_conv = nn.Conv1d(in_features, hidden_features, kernel_size=1, stride=1)
        self.fc1_bn = nn.BatchNorm1d(hidden_features)
        self.fc1_spike = MultiSpike()

        self.fc2_conv = nn.Conv1d(
            hidden_features, out_features, kernel_size=1, stride=1
        )
        self.fc2_bn = nn.BatchNorm1d(out_features)
        self.fc2_spike = MultiSpike()

        self.c_hidden = hidden_features
        self.c_output = out_features

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        x = x.flatten(2)
        x = self.fc1_spike(x)
        x = self.fc1_conv(x)
        x = self.fc1_bn(x).reshape(B, self.c_hidden, N).contiguous()
        x = self.fc2_spike(x)
        x = self.fc2_conv(x)
        x = self.fc2_bn(x).reshape(B, C, H, W).contiguous()

        return x

class MS_Attention_linear(nn.Module):
    """可配置的脉冲线性注意力。

    通过三个开关控制消融组件（默认全关 = baseline）：
      use_rf     : V 分支插入 RFLayer（谐振核，长程频域调制）
      use_lif    : V 分支 spike 用 TokenLIF 替换（token 维漏电积分-发放）
      use_bimask : 打分矩阵 A=q·kᵀ 上叠加 LION 双向衰减掩码
    """
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        sr_ratio=1,
        lamda_ratio=1,
        use_rf=False,
        use_lif=False,
        use_bimask=False,
    ):
        super().__init__()
        assert (
            dim % num_heads == 0
        ), f"dim {dim} should be divided by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        self.scale = (dim//num_heads) ** -0.5
        self.lamda_ratio = lamda_ratio
        self.use_rf = use_rf
        self.use_lif = use_lif
        self.use_bimask = use_bimask

        self.head_spike = MultiSpike()

        self.q_conv = nn.Sequential(nn.Conv2d(dim, dim, 1, 1, bias=False), nn.BatchNorm2d(dim))

        self.k_conv = nn.Sequential(nn.Conv2d(dim, dim, 1, 1, bias=False), nn.BatchNorm2d(dim))

        self.k_spike = MultiSpike()

        # V 分支：Conv2d [→ RFLayer] → BN；RFLayer 仅在 use_rf 时插入
        C_v = int(dim * lamda_ratio)
        v_layers = [nn.Conv2d(dim, C_v, 1, 1, bias=False)]
        if use_rf:
            v_layers.append(RFLayer(C_v))
        v_layers.append(nn.BatchNorm2d(C_v))
        self.v_conv = nn.Sequential(*v_layers)

        # V 分支 spike 神经元：use_lif 时替换为 token 维 LIF
        if use_lif:
            self.v_spike = TokenLIF(C_v)
        else:
            self.v_spike = MultiSpike()

        self.attn_spike = MultiSpike()

        self.proj_conv = nn.Sequential(
            nn.Conv2d(dim*lamda_ratio, dim, 1, 1, bias=False), nn.BatchNorm2d(dim)
        )

        if use_bimask:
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
        B, C, H, W = x.shape
        N = H * W
        C_v = int(C*self.lamda_ratio)

        x = self.head_spike(x)

        q = self.q_conv(x)
        k = self.k_conv(x)
        v = self.v_conv(x)

        # q = self.q_spike(q)
        q = q.flatten(2)
        q = (
            q.transpose(-1, -2)
            .reshape(B, N, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
            .contiguous()
        )

        k = self.k_spike(k)
        k = k.flatten(2)
        k = (
            k.transpose(-1, -2)
            .reshape(B, N, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
            .contiguous()
        )

        v = self.v_spike(v)
        v = v.flatten(2)
        v = (
            v.transpose(-1, -2)
            .reshape(B, N, self.num_heads, C_v // self.num_heads)
            .permute(0, 2, 1, 3)
            .contiguous()
        )

        x = q @ k.transpose(-2, -1)                          # (B,h,N,N)
        if self.use_bimask:
            M = self._build_decay_mask(N, x.device, x.dtype) # (h,N,N)
            x = x * M                                        # 广播到 (B,h,N,N)
        x = (x @ v) * (self.scale*2)

        x = x.transpose(2, 3).reshape(B, C_v, N).contiguous()
        x = self.attn_spike(x)
        x = x.reshape(B, C_v, H, W)
        x = self.proj_conv(x).reshape(B, C, H, W)

        return x


class MS_Block_Spike_SepConv(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        sr_ratio=1,
        init_values = 1e-6,
        use_rf=False,
        use_lif=False,
        use_bimask=False,
    ):
        super().__init__()

        self.conv = SepConv_Spike(dim=dim, kernel_size=3, padding=1)

        self.attn = MS_Attention_linear(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            sr_ratio=sr_ratio,
            lamda_ratio=4,
            use_rf=use_rf,
            use_lif=use_lif,
            use_bimask=use_bimask,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MS_MLP(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)


    def forward(self, x):
        x = x + self.conv(x)
        x = x + self.attn(x)
        x = x + self.mlp(x)

        return x


class MS_DownSampling(nn.Module):
    def __init__(
        self,
        in_channels=2,
        embed_dims=256,
        kernel_size=3,
        stride=2,
        padding=1,
        first_layer=True,
        T=None,
    ):
        super().__init__()

        self.encode_conv = nn.Conv2d(
            in_channels,
            embed_dims,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )

        self.encode_bn = nn.BatchNorm2d(embed_dims)
        self.first_layer = first_layer
        if not first_layer:
            self.encode_spike = MultiSpike()

    def forward(self, x):

        if hasattr(self, "encode_spike"):
            x = self.encode_spike(x)
        x = self.encode_conv(x)
        x = self.encode_bn(x)

        return x

class Spiking_vit_MetaFormer_Spike_SepConv(nn.Module):
    def __init__(
        self,
        img_size_h=128,
        img_size_w=128,
        patch_size=16,
        in_channels=2,
        num_classes=11,
        embed_dim=[64, 128, 256],
        num_heads=[1, 2, 4],
        mlp_ratios=[4, 4, 4],
        qkv_bias=False,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        depths=[6, 8, 6],
        sr_ratios=[8, 4, 2],
        use_rf=False,
        use_lif=False,
        use_bimask=False,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.depths = depths
        # 记录消融配置，便于日志/复现
        self.use_rf = use_rf
        self.use_lif = use_lif
        self.use_bimask = use_bimask

        dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, depths)
        ]  # stochastic depth decay rule

        self.downsample1_1 = MS_DownSampling(
            in_channels=in_channels,
            embed_dims=embed_dim[0] // 2,
            kernel_size=7,
            stride=2,
            padding=3,
            first_layer=True,

        )

        self.ConvBlock1_1 = nn.ModuleList(
            [MS_ConvBlock_spike_SepConv(dim=embed_dim[0] // 2, mlp_ratio=mlp_ratios)]
        )

        self.downsample1_2 = MS_DownSampling(
            in_channels=embed_dim[0] // 2,
            embed_dims=embed_dim[0],
            kernel_size=3,
            stride=2,
            padding=1,
            first_layer=False,
        )

        self.ConvBlock1_2 = nn.ModuleList(
            [MS_ConvBlock_spike_SepConv(dim=embed_dim[0], mlp_ratio=mlp_ratios)]
        )

        self.downsample2 = MS_DownSampling(
            in_channels=embed_dim[0],
            embed_dims=embed_dim[1],
            kernel_size=3,
            stride=2,
            padding=1,
            first_layer=False,
        )

        self.ConvBlock2_1 = nn.ModuleList(
            [MS_ConvBlock_spike_SepConv(dim=embed_dim[1], mlp_ratio=mlp_ratios)]
        )

        self.ConvBlock2_2 = nn.ModuleList(
            [MS_ConvBlock_spike_SepConv(dim=embed_dim[1], mlp_ratio=mlp_ratios)]
        )

        self.downsample3 = MS_DownSampling(
            in_channels=embed_dim[1],
            embed_dims=embed_dim[2],
            kernel_size=3,
            stride=2,
            padding=1,
            first_layer=False,
        )

        self.block3 = nn.ModuleList(
            [
                MS_Block_Spike_SepConv(
                    dim=embed_dim[2],
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratios,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[j],
                    norm_layer=norm_layer,
                    sr_ratio=sr_ratios,
                    use_rf=use_rf,
                    use_lif=use_lif,
                    use_bimask=use_bimask,
                )
                for j in range(6)
            ]
        )

        self.downsample4 = MS_DownSampling(
            in_channels=embed_dim[2],
            embed_dims=embed_dim[3],
            kernel_size=3,
            stride=1,
            padding=1,
            first_layer=False,

        )

        self.block4 = nn.ModuleList(
            [
                MS_Block_Spike_SepConv(
                    dim=embed_dim[3],
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratios,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[j],
                    norm_layer=norm_layer,
                    sr_ratio=sr_ratios,
                    use_rf=use_rf,
                    use_lif=use_lif,
                    use_bimask=use_bimask,
                )
                for j in range(2)
            ]
        )

        self.head = (
            nn.Linear(embed_dim[3], num_classes) if num_classes > 0 else nn.Identity()
        )
        self.spike = MultiSpike(Norm=1)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        x = self.downsample1_1(x)
        for blk in self.ConvBlock1_1:
            x = blk(x)
        x = self.downsample1_2(x)
        for blk in self.ConvBlock1_2:
            x = blk(x)

        x = self.downsample2(x)
        for blk in self.ConvBlock2_1:
            x = blk(x)
        for blk in self.ConvBlock2_2:
            x = blk(x)

        x = self.downsample3(x)
        for blk in self.block3:
            x = blk(x)

        x = self.downsample4(x)
        for blk in self.block4:
            x = blk(x)

        return x  # T,B,C,N

    def forward(self, x):
        x = self.forward_features(x) # B,C,H,W
        x = x.flatten(2).mean(2)
        x = self.spike(x)
        x = self.head(x)
        return x


# =============================================================================
# 模型工厂
# -----------------------------------------------------------------------------
# _build_s(...) 统一构造 5.1M 的 _s 规模主干；消融只切换 use_rf/use_lif/use_bimask。
# 每个消融配置对应一个独立的 register 名，train.sh 只需改 --model / --output_dir。
# =============================================================================

def _build_s(use_rf=False, use_lif=False, use_bimask=False, **kwargs):
    return Spiking_vit_MetaFormer_Spike_SepConv(
        img_size_h=224,
        img_size_w=224,
        patch_size=16,
        embed_dim=[32, 64, 128, 192],
        num_heads=8,
        mlp_ratios=4,
        in_channels=3,
        num_classes=1000,
        qkv_bias=False,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        depths=8,
        sr_ratios=1,
        use_rf=use_rf,
        use_lif=use_lif,
        use_bimask=use_bimask,
        **kwargs,
    )


# ---------------- 消融网格（_s / 5.1M） ----------------
def Efficient_Spiking_Transformer_s_baseline(**kwargs):
    """Baseline：脉冲线性注意力，无任何组件。"""
    return _build_s(use_rf=False, use_lif=False, use_bimask=False, **kwargs)

def Efficient_Spiking_Transformer_s_rf(**kwargs):
    """+ RF Layer：V 分支加谐振核。"""
    return _build_s(use_rf=True, use_lif=False, use_bimask=False, **kwargs)

def Efficient_Spiking_Transformer_s_lif(**kwargs):
    """+ LIF Layer：V 分支 spike 换成 token 维 LIF。"""
    return _build_s(use_rf=False, use_lif=True, use_bimask=False, **kwargs)

def Efficient_Spiking_Transformer_s_bimask(**kwargs):
    """+ BiMask：打分矩阵加 LION 双向衰减掩码。"""
    return _build_s(use_rf=False, use_lif=False, use_bimask=True, **kwargs)

def Efficient_Spiking_Transformer_s_lif_bimask(**kwargs):
    """+ LIF-BiMask：token 维 LIF + LION 双向衰减掩码。"""
    return _build_s(use_rf=False, use_lif=True, use_bimask=True, **kwargs)

def Efficient_Spiking_Transformer_s_ours(**kwargs):
    """Ours（全量）：RFLayer + BiMask（= version1）。"""
    return _build_s(use_rf=True, use_lif=False, use_bimask=True, **kwargs)


# ---------------- 兼容 version1 命名（默认 = Ours：RF + BiMask） ----------------
def Efficient_Spiking_Transformer_l(**kwargs):
    #19.0M
    model = Spiking_vit_MetaFormer_Spike_SepConv(
        img_size_h=224,
        img_size_w=224,
        patch_size=16,
        embed_dim=[64, 128, 256, 360],
        num_heads=8,
        mlp_ratios=4,
        in_channels=3,
        num_classes=1000,
        qkv_bias=False,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        depths=8,
        sr_ratios=1,
        use_rf=True,
        use_lif=False,
        use_bimask=True,
        **kwargs,
    )
    return model

def Efficient_Spiking_Transformer_m(**kwargs):
    #10.0M
    model = Spiking_vit_MetaFormer_Spike_SepConv(
        img_size_h=224,
        img_size_w=224,
        patch_size=16,
        embed_dim=[48, 96, 192, 240],
        num_heads=8,
        mlp_ratios=4,
        in_channels=3,
        num_classes=1000,
        qkv_bias=False,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        depths=8,
        sr_ratios=1,
        use_rf=True,
        use_lif=False,
        use_bimask=True,
        **kwargs,
    )
    return model


def Efficient_Spiking_Transformer_s(**kwargs):
    #5.1M  —— 默认 = Ours（RF + BiMask），与 version1 一致
    return _build_s(use_rf=True, use_lif=False, use_bimask=True, **kwargs)

def Efficient_Spiking_Transformer_t(**kwargs):
    model = Spiking_vit_MetaFormer_Spike_SepConv(
        img_size_h=224,
        img_size_w=224,
        patch_size=16,
        embed_dim=[24, 48, 96, 128],
        num_heads=8,
        mlp_ratios=4,
        in_channels=3,
        num_classes=1000,
        qkv_bias=False,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        depths=8,
        sr_ratios=1,
        use_rf=True,
        use_lif=False,
        use_bimask=True,
        **kwargs,
    )
    return model




from timm.models import create_model
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

if __name__ == "__main__":
    # 逐个消融配置：构建 + 前向 + 参数量
    configs = {
        "baseline":    Efficient_Spiking_Transformer_s_baseline,
        "+RF":         Efficient_Spiking_Transformer_s_rf,
        "+LIF":        Efficient_Spiking_Transformer_s_lif,
        "+BiMask":     Efficient_Spiking_Transformer_s_bimask,
        "+LIF-BiMask": Efficient_Spiking_Transformer_s_lif_bimask,
        "Ours":        Efficient_Spiking_Transformer_s_ours,
    }
    x = torch.randn(1, 3, 224, 224)
    for name, fn in configs.items():
        model = fn()
        y = model(x)
        n_param = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[{name:12s}] out={tuple(y.shape)}  params={n_param/1e6:.3f}M  "
              f"rf={model.use_rf} lif={model.use_lif} bimask={model.use_bimask}")
