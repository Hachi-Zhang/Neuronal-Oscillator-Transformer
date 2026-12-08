import torch
import torch.nn as nn
from spikingjelly.clock_driven.neuron import MultiStepLIFNode
from timm.models.layers import to_2tuple, trunc_normal_, DropPath
from timm.models.registry import register_model
from timm.models.vision_transformer import _cfg
import torch.nn.functional as F
from functools import partial
import time
import math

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
        B, C, N= x.shape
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

    
class S_MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.res = in_features == hidden_features
        self.fc1_conv = nn.Conv2d(in_features, hidden_features, kernel_size=1, stride=1)
        self.fc1_bn = nn.BatchNorm2d(hidden_features)
        self.fc1_lif = MultiStepLIFNode(detach_reset=True, backend="cupy")

        self.fc2_conv = nn.Conv2d(hidden_features, out_features, kernel_size=1, stride=1)
        self.fc2_bn = nn.BatchNorm2d(out_features)
        self.fc2_lif = MultiStepLIFNode(detach_reset=True, backend="cupy")

        self.c_hidden = hidden_features
        self.c_output = out_features

    def forward(self, x=None):
        T, B, C, H, W = x.shape
        identity = x

        x = self.fc1_lif(x)
        x = self.fc1_conv(x.flatten(0, 1))
        x = self.fc1_bn(x).reshape(T, B, self.c_hidden, H, W).contiguous()
        if self.res:
            x = identity + x
            identity = x
        x = self.fc2_lif(x)
        x = self.fc2_conv(x.flatten(0, 1))
        x = self.fc2_bn(x).reshape(T, B, C, H, W).contiguous()

        x = x + identity
        return x


class Block_QKA(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0
    ):
        super().__init__()
        self.attn = Token_QK_Attention(
            dim,
            num_heads=num_heads,
        )
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = S_MLP(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
        )

    def forward(self, x):
        x = self.attn(x)
        x = self.mlp(x)
        return x
    
class Token_QK_Attention(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads

        self.q_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.q_bn = nn.BatchNorm1d(dim)
        self.q_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.k_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.k_bn = nn.BatchNorm1d(dim)
        self.k_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.attn_lif = MultiStepLIFNode(tau=2.0, v_threshold=0.5, detach_reset=True, backend='cupy')

        self.proj_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1)
        self.proj_bn = nn.BatchNorm1d(dim)
        self.proj_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')


    def forward(self, x):
        T, B, C, H, W = x.shape

        identity = x
        x = self.proj_lif(x)
        x = x.flatten(3)
        T, B, C, N = x.shape
        x_for_qkv = x.flatten(0, 1)

        q_conv_out = self.q_conv(x_for_qkv)
        q_conv_out = self.q_bn(q_conv_out).reshape(T, B, C, N)
        q_conv_out = self.q_lif(q_conv_out)
        q = q_conv_out.unsqueeze(2).reshape(T, B, self.num_heads, C // self.num_heads, N)

        k_conv_out = self.k_conv(x_for_qkv)
        k_conv_out = self.k_bn(k_conv_out).reshape(T, B, C, N)
        k_conv_out = self.k_lif(k_conv_out)
        k = k_conv_out.unsqueeze(2).reshape(T, B, self.num_heads, C // self.num_heads, N)

        q = torch.sum(q, dim = 3, keepdim = True)
        attn = self.attn_lif(q)
        x = torch.mul(attn, k)

        x = x.flatten(2, 3) #T, B, C, N
        x = self.proj_bn(self.proj_conv(x.flatten(0, 1))).reshape(T, B, C, H, W) #T*B, C, N --> T, B, C, H, W
        
        x = x + identity

        return x


class SSA_DWC(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        self.scale = 0.125
        self.x_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.q_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1,bias=False)
        self.q_bn = nn.BatchNorm1d(dim)
        self.q_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.k_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1,bias=False)
        self.k_bn = nn.BatchNorm1d(dim)
        self.k_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.v_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1,bias=False)
        self.v_bn = nn.BatchNorm1d(dim)
        self.v_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')
        self.attn_lif = MultiStepLIFNode(tau=2.0, v_threshold=0.5, detach_reset=True, backend='cupy')

        self.proj_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1)
        self.proj_bn = nn.BatchNorm1d(dim)

        self.dwc_neuron = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')
        self.dwc = nn.Conv2d(dim, dim, kernel_size=5, padding=5//2, groups=dim)
        self.dwc_bn = nn.BatchNorm2d(dim)
        
        
    def forward(self, x):
        T,B,C,H,W = x.shape
        identity = x
        x = self.x_lif(x)
        x = x.flatten(3).contiguous()
        
        T, B, C, N = x.shape
        x_for_qkv = x.flatten(0, 1).contiguous()
        q_conv_out = self.q_conv(x_for_qkv)
        q_conv_out = self.q_bn(q_conv_out).reshape(T,B,C,N).contiguous()
        q_conv_out = self.q_lif(q_conv_out)
        q = q_conv_out.transpose(-1, -2).reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        k_conv_out = self.k_conv(x_for_qkv)
        k_conv_out = self.k_bn(k_conv_out).reshape(T,B,C,N).contiguous()
        k_conv_out = self.k_lif(k_conv_out)
        k = k_conv_out.transpose(-1, -2).reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        v_conv_out = self.v_conv(x_for_qkv)
        v_conv_out = self.v_bn(v_conv_out).reshape(T,B,C,N).contiguous()
        v_conv_out = self.v_lif(v_conv_out)
        v = v_conv_out.transpose(-1, -2).reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        x = k.transpose(-2,-1) @ v
        x = (q @ x) * self.scale

        x = x.transpose(3, 4).reshape(T, B, C, N).contiguous()
        x = self.attn_lif(x)
        x = x.flatten(0,1)
        x = self.proj_bn(self.proj_conv(x)).reshape(T,B,C,H,W)
        
        # for enhancing high freq information
        x = self.dwc_neuron(x).flatten(0, 1).contiguous()
        x = self.dwc(x)
        x = self.dwc_bn(x).reshape(T,B,C,H,W)
        
        x = x + identity # membrane shortcut
        return x
    
class Block_SSA_DWC(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
    ):
        super().__init__()
        self.attn = SSA_DWC(
            dim,
            num_heads=num_heads,
        )
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = S_MLP(in_features=dim, hidden_features=mlp_hidden_dim)

    def forward(self, x):
        x = self.attn(x)
        x = self.mlp(x)
        return x
    
class SSA(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        self.scale = 0.125
        self.x_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.q_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1,bias=False)
        self.q_bn = nn.BatchNorm1d(dim)
        # self.q_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.k_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1,bias=False)
        self.k_bn = nn.BatchNorm1d(dim)
        self.k_lif = MultiStepLIFNode(tau=2.0, detach_reset=True, backend='cupy')

        self.v_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1,bias=False)
        self.v_rf = RFLayer(dim)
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
        identity = x
        x = self.x_lif(x)
        x = x.flatten(3).contiguous()

        T, B, C, N = x.shape
        x_for_qkv = x.flatten(0, 1).contiguous()
        q_conv_out = self.q_conv(x_for_qkv)
        q_conv_out = self.q_bn(q_conv_out).reshape(T,B,C,N).contiguous()
        # q_conv_out = self.q_lif(q_conv_out)
        q = q_conv_out.transpose(-1, -2).reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        k_conv_out = self.k_conv(x_for_qkv)
        k_conv_out = self.k_bn(k_conv_out).reshape(T,B,C,N).contiguous()
        k_conv_out = self.k_lif(k_conv_out)
        k = k_conv_out.transpose(-1, -2).reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        v_conv_out = self.v_conv(x_for_qkv)                  # (T*B, C, N) 膜电位
        v_conv_out = self.v_rf(v_conv_out)
        v_conv_out = self.v_bn(v_conv_out)
        # ---
        v_conv_out = self.v_lif(v_conv_out)
        v = v_conv_out.transpose(-1, -2).reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        # 双向衰减的完整线性注意力：Y = SCALE((Q Kᵀ ⊙ M) V)
        # N=196，直接用 N×N 全注意力（无需 chunkwise）；M 与输入无关，保持脉冲驱动
        attn = q @ k.transpose(-2, -1)                       # (T,B,h,N,N)
        M = self._build_decay_mask(N, attn.device, attn.dtype)   # (h,N,N)
        attn = attn * M                                      # 广播到 (T,B,h,N,N)
        x = (attn @ v) * self.scale                          # (T,B,h,N,d)

        x = x.transpose(3, 4).reshape(T, B, C, N).contiguous()
        x = self.attn_lif(x)
        x = x.flatten(0,1)
        x = (self.proj_bn(self.proj_conv(x)).reshape(T,B,C,H,W))
        
        x = x + identity
        return x
    
class Block_SSA(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
    ):
        super().__init__()
        self.attn = SSA(
            dim,
            num_heads=num_heads,
        )
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = S_MLP(in_features=dim, hidden_features=mlp_hidden_dim)

    def forward(self, x):
        x = self.attn(x)
        x = self.mlp(x)
        return x
    
class Max_Mixer(nn.Module):
    def __init__(self, dim):
        super(Max_Mixer, self).__init__()
        self.pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1, dilation=1, ceil_mode=False)
        
    def forward(self, x=None):
        T, B, C, H, W = x.shape #T, B, C, H, W
        x = self.pool(x.flatten(0,1).contiguous()).reshape(T, B, -1, H, W).contiguous() #- x
        
        return x

class Block_Max(nn.Module):
    def __init__(self, dim, mlp_ratio=4.):
        super().__init__()
        self.mixer = Max_Mixer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = S_MLP(in_features=dim, hidden_features=mlp_hidden_dim)

    def forward(self, x):
        x = self.mixer(x) #T, B, C, H, W
        x = self.mlp(x) #T, B, C, H, W
        return x

class Avg_Mixer(nn.Module):
    def __init__(self, dim):
        super(Avg_Mixer, self).__init__()
        self.pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1, ceil_mode=False, count_include_pad=False)
        
    def forward(self, x=None):
        T, B, C, H, W = x.shape #T, B, C, H, W
        x = self.pool(x.flatten(0,1).contiguous()).reshape(T, B, -1, H, W).contiguous() 
        
        return x

class Block_Avg(nn.Module):
    def __init__(self, dim, mlp_ratio=4.):
        super().__init__()
        self.mixer = Avg_Mixer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = S_MLP(in_features=dim, hidden_features=mlp_hidden_dim)

    def forward(self, x):
        x = self.mixer(x) #T, B, C, H, W
        x = self.mlp(x) #T
        return x
    
class Mixer_identity(nn.Module):
    def __init__(self, dim):
        super(Mixer_identity, self).__init__()
        
    def forward(self, x=None):
 
        return x

class Block_identity(nn.Module):
    def __init__(self, dim, mlp_ratio=4.):
        super().__init__()
        self.mixer = Mixer_identity(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = S_MLP(in_features=dim, hidden_features=mlp_hidden_dim)

    def forward(self, x):
        x = self.mixer(x) #T, B, C, H, W
        x = self.mlp(x) #T
        return x

class Mixer_DWC3(nn.Module):
    def __init__(self, dim):
        super(Mixer_DWC3, self).__init__()
        
        self.conv = nn.Conv2d(dim, dim, kernel_size=3, padding=3//2, groups=dim)
        self.conv_bn = nn.BatchNorm2d(dim)
        self.conv_neuron = MultiStepLIFNode(tau=2.0, detach_reset=True, backend="cupy")
        
    def forward(self, x=None):
        T, B, C, H, W = x.shape #T, B, C, H, W
        identity = x

        x = self.conv_neuron(x).reshape(T* B, -1, H, W).contiguous()
        x = self.conv(x)
        x = self.conv_bn(x).reshape(T, B, -1, H, W).contiguous()

        x = x + identity
        
        return x

class Block_DWC3(nn.Module):
    def __init__(self, dim, mlp_ratio=4.):
        super().__init__()
        self.mixer = Mixer_DWC3(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = S_MLP(in_features=dim, hidden_features=mlp_hidden_dim)

    def forward(self, x):
        x = self.mixer(x) #T, B, C, H, W
        x = self.mlp(x) #T
        return x
    
class Mixer_DWC5(nn.Module):
    def __init__(self, dim):
        super(Mixer_DWC5, self).__init__()

        self.conv = nn.Conv2d(dim, dim, kernel_size=5, padding=5//2, groups=dim)
        self.conv_bn = nn.BatchNorm2d(dim)
        self.conv_neuron = MultiStepLIFNode(tau=2.0, detach_reset=True, backend="cupy")
        
    def forward(self, x=None):
        T, B, C, H, W = x.shape #T, B, C, H, W
        identity = x

        x = self.conv_neuron(x).reshape(T* B, -1, H, W).contiguous()
        x = self.conv(x)
        x = self.conv_bn(x).reshape(T, B, -1, H, W).contiguous()

        x = x + identity
        
        return x

class Block_DWC5(nn.Module):
    def __init__(self, dim, mlp_ratio=4.):
        super().__init__()
        self.mixer = Mixer_DWC5(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = S_MLP(in_features=dim, hidden_features=mlp_hidden_dim)

    def forward(self, x):
        x = self.mixer(x) #T, B, C, H, W
        x = self.mlp(x) #T
        return x
 
class Mixer_DWC7(nn.Module):
    def __init__(self, dim):
        super(Mixer_DWC7, self).__init__()

        self.conv5 = nn.Conv2d(dim, dim, kernel_size=7, padding=7//2, groups=dim)
        self.conv5_bn = nn.BatchNorm2d(dim)
        self.conv5_neuron = MultiStepLIFNode(tau=2.0, detach_reset=True, backend="cupy")
        
    def forward(self, x=None):
        T, B, C, H, W = x.shape #T, B, C, H, W
        identity = x

        x = self.conv5_neuron(x).reshape(T* B, -1, H, W).contiguous()
        x = self.conv5(x)
        x = self.conv5_bn(x).reshape(T, B, -1, H, W).contiguous()

        x = x + identity
        
        return x

class Block_DWC7(nn.Module):
    def __init__(self, dim, mlp_ratio=4.):
        super().__init__()
        self.mixer = Mixer_DWC7(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = S_MLP(in_features=dim, hidden_features=mlp_hidden_dim)

    def forward(self, x):
        x = self.mixer(x) #T, B, C, H, W
        x = self.mlp(x) #T
        return x
    