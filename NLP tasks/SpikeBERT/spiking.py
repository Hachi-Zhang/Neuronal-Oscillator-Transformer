# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
import math


class RFLayer(nn.Module):
    """共振 / 振荡核子层（Resonate-and-Fire 风格）——对 V 做长程频域调制。

    参照 PAMI/spikingformer/version1/model.py 的 RFLayer 适配而来。
    接口：forward(x: [*, C, N]) -> [*, C, N]，沿最后一维(序列 N)做复数振荡核 FFT 卷积，
    用一组可学习的 (衰减 tau, 频率 omega, 步长 dt) 复指数核对每个通道做长程调制，
    核做 L2 归一化后用逐通道 gain 把幅度拉回发放区间。
    """
    def __init__(self, dim, dt_min=0.01, dt_max=0.03,
                 omega_min=5.0, omega_max=60.0, tau_init=2.0, output='magnitude'):
        super().__init__()
        self.dim = dim
        self.output_mode = output
        log_dt = torch.rand(dim) * (math.log(dt_max) - math.log(dt_min)) \
                 + math.log(dt_min)
        self.log_dt = nn.Parameter(log_dt)
        log_tau = torch.log(torch.full((dim,), float(tau_init)))
        self.log_tau = nn.Parameter(log_tau)

        log_omega = torch.rand(dim) * (math.log(omega_max) - math.log(omega_min)) \
                    + math.log(omega_min)
        self.omega = nn.Parameter(log_omega)            # 存的是 log(omega)，forward 里 exp 回来

        # 可学习逐通道增益：RF 核做了 L2 归一化会压低幅度，用 gain 让网络自行把幅度
        # 拉回脉冲发放区间，不必完全依赖后面的归一化兜底（更稳、防熄火）。初始=1。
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
        B, C, N = x.shape                                 # 这里 B 泛指 batch 维(可为 T*B)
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


class ElasticBiSpiking(torch.autograd.Function):
    """
        Modified from Learned Step-size Quantization.
        https://arxiv.org/abs/1902.08153
    """
    @staticmethod
    def forward(ctx, input, alpha, num_bits, layerwise):
        """
        :param input: input to be quantized
        :param alpha: the step size
        :param num_bits: quantization bits
        :param layerwise: rowwise quant
        :return: quantized output
        """
        if not layerwise:
            # TODO
            raise NotImplementedError
        ctx.num_bits = num_bits
        if num_bits == 32:
            return input
        elif num_bits == 1 or num_bits == 2:
            Qn = -1
            Qp = 1

        eps = torch.tensor(0.00001).float().to(alpha.device)
        if alpha.item() == 1.0 and (not alpha.initialized):
            alpha.initialize_wrapper(input, num_bits, symmetric=True, init_method='default')
        alpha = torch.where(alpha > eps, alpha, eps)
        assert alpha > 0, 'alpha = {:.6f} becomes non-positive'.format(alpha)

        grad_scale = 1.0 / math.sqrt(input.numel()) if not Qp else 1.0 / math.sqrt(input.numel() * Qp)
        ctx.save_for_backward(input, alpha)
        ctx.other = grad_scale, Qn, Qp
        if num_bits == 1:
            q_w = input.sign()  ################################## binary
        else:
            q_w = (input / alpha).round().clamp(Qn, Qp)  ###################### ternary
        w_q = q_w * alpha
        return w_q

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.num_bits == 32:
            return grad_output, None, None, None

        input_, alpha = ctx.saved_tensors
        grad_scale, Qn, Qp = ctx.other
        q_w = input_ / alpha
        indicate_small = (q_w < Qn).float()
        indicate_big = (q_w > Qp).float()
        indicate_middle = 1.0 - indicate_small - indicate_big # this is more cpu-friendly than torch.ones(input_.shape)
        if ctx.num_bits == 1:
            grad_alpha = ((input_.sign()) * grad_output * grad_scale).sum().unsqueeze(dim=0)
        else:
            grad_alpha = ((indicate_small * Qn + indicate_big * Qp + indicate_middle * (
                    -q_w + q_w.round())) * grad_output * grad_scale).sum().unsqueeze(dim=0)
        grad_input = indicate_middle * grad_output
        return grad_input, grad_alpha, None, None


class AlphaInit(nn.Parameter):
    def __init__(self, tensor,  requires_grad=True):
        super(AlphaInit, self).__new__(nn.Parameter, data=tensor, requires_grad=requires_grad)
        self.initialized = False

    def _initialize(self, init_tensor):
        assert not self.initialized, 'already initialized.'
        self.data.copy_(init_tensor)
        self.initialized = True

    def initialize_wrapper(self, tensor, num_bits, symmetric, init_method='default'):
        Qp = 2 ** (num_bits - 1) - 1 if symmetric else 2 ** (num_bits) - 1
        if Qp == 0:
            Qp = 1.0
        if init_method == 'default':
            init_val = 2 * tensor.abs().mean() / math.sqrt(Qp) if symmetric \
                else 4 * tensor.abs().mean() / math.sqrt(Qp)
        elif init_method == 'uniform':
            init_val = 1./(2*Qp+1) if symmetric else 1./Qp

        self._initialize(init_val)


class SpikeLinear(nn.Linear):

    def __init__(self,  *kargs, symmetric=True, bias=True, config=None):
        super(SpikeLinear, self).__init__(*kargs,bias=True)
        self.weight_bits = config.weight_bits
        self.quantize_act = config.quantize_act
        
        self.register_buffer('weight_clip_val', torch.tensor([config.clip_val]))
        
        self.input_bits = config.input_bits
        
        self.T = config.T
        self.act_clip_val = nn.ParameterList([AlphaInit(torch.tensor(1.0), requires_grad =False) for i in range(self.T)])
        self.act_quantizer = ElasticBiSpiking


    def forward(self, input):
        # quantize weight
        assert len(self.weight.size()) == 2

        weight = self.weight
        mem = torch.zeros_like(input[0]).cuda()
        output = torch.zeros_like(input).cuda()
        mem_old = 0
        for i in range(self.T):
            if i == 0:
                mem = input[0]
            else:
                mem = mem_old * 0.25 * (self.act_clip_val[i-1].detach() - output[i-1].detach()) + input[i]

            output[i] = self.act_quantizer.apply(mem, self.act_clip_val[i], self.input_bits, True)
            mem_old = mem.clone()
        
        out = nn.functional.linear(output, weight)
        if not self.bias is None:
            out += self.bias.view(1, -1).expand_as(out)

        return out


class QuantizeEmbedding(nn.Embedding):

    def __init__(self,  *kargs,padding_idx=None, config = None):
        print('init quantize emb')
        super(QuantizeEmbedding, self).__init__(*kargs, padding_idx = padding_idx)
        self.weight_bits = config.weight_bits
        self.layerwise = False
        self.register_buffer('weight_clip_val', torch.tensor([-config.clip_val, config.clip_val]))

    def forward(self, input):
        assert len(self.weight.size()) == 2
        real_weights = self.weight
        if self.weight_bits == 1:
            scaling_factor = torch.mean(abs(real_weights), dim=1, keepdim=True).detach()
            quan_weights_no_grad = scaling_factor * (torch.sign(real_weights/scaling_factor))
        elif self.weight_bits == 2:
            scaling_factor = 4/3 * torch.mean(abs(real_weights), dim=1, keepdim=True).detach()
            quan_weights_no_grad = scaling_factor * (torch.round(torch.clamp(real_weights/scaling_factor, -1, 1)))
        else:
            raise NotImplementedError

        weight = quan_weights_no_grad.detach() - real_weights.detach() + real_weights

        out = nn.functional.embedding(
            input, weight, self.padding_idx, self.max_norm,
            self.norm_type, self.scale_grad_by_freq, self.sparse)
        return out





