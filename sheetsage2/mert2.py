"""MERT-v2 ConvNeXt/Conformer audio encoder (standalone PyTorch, no ComfyUI)."""

import torch
from torch import nn
from torch.nn import functional as F


def attention(q, k, v, heads, mask=None, skip_reshape=False, skip_output_reshape=False):
    """Scaled dot-product attention (same layout conventions as the reference impl)."""
    if skip_reshape:
        b, _, _, dim_head = q.shape
    else:
        b, seq, dim = q.shape
        dim_head = dim // heads
        q = q.view(b, seq, heads, dim_head).transpose(1, 2)
        k = k.view(b, -1, heads, dim_head).transpose(1, 2)
        v = v.view(b, -1, heads, dim_head).transpose(1, 2)
    if mask is not None:
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
    if not skip_output_reshape:
        out = out.transpose(1, 2).reshape(b, -1, heads * dim_head)
    return out


def apply_rope_split_half(xq, xk, freqs_cis):
    """Split-half RoPE, matching comfy_kitchen.apply_rope_split_half."""
    def rot(t):
        d = t.shape[-1] // 2
        tf = t.float()
        t1, t2 = tf[..., :d], tf[..., d:]
        c = freqs_cis[..., 0, 0]
        s = freqs_cis[..., 1, 0]
        return torch.cat((t1 * c - t2 * s, t1 * s + t2 * c), dim=-1).to(t.dtype)
    return rot(xq), rot(xk)


class MelFrontend(nn.Module):
    def __init__(self, device=None):
        super().__init__()
        self.register_buffer("mel_mean", torch.empty(128, device=device, dtype=torch.float32))
        self.register_buffer("mel_std", torch.empty(128, device=device, dtype=torch.float32))
        self.spectrogram = nn.Module()
        self.spectrogram.register_buffer("window", torch.empty(2048, device=device, dtype=torch.float32))
        self.mel_scale = nn.Module()
        self.mel_scale.register_buffer("fb", torch.empty(1025, 128, device=device, dtype=torch.float32))

    def forward(self, waveform):
        window = self.spectrogram.window.to(device=waveform.device, dtype=waveform.dtype)
        spectrum = torch.stft(waveform, n_fft=2048, hop_length=240, win_length=2048,
                              window=window, return_complex=True).abs().square()
        fb = self.mel_scale.fb.to(device=waveform.device, dtype=waveform.dtype)
        mel = spectrum.transpose(-1, -2) @ fb
        mel = 10.0 * mel.clamp_min(1e-10).log10()
        mean = self.mel_mean.to(device=waveform.device, dtype=waveform.dtype)
        std = self.mel_std.to(device=waveform.device, dtype=waveform.dtype)
        return (mel[:, :-1] - mean) / std.clamp_min(1e-5)


class Transpose(nn.Module):
    def forward(self, x):
        return x.transpose(1, 2)


class GlobalResponseNorm(nn.Module):
    def __init__(self, dim, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(1, 1, dim, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.empty(1, 1, dim, device=device, dtype=dtype))

    def forward(self, x):
        magnitude = torch.linalg.vector_norm(x, dim=1, keepdim=True)
        normalized = magnitude / (magnitude.mean(dim=-1, keepdim=True) + 1e-6)
        weight = self.weight.to(device=x.device, dtype=x.dtype)
        bias = self.bias.to(device=x.device, dtype=x.dtype)
        return weight * (x * normalized) + bias + x


class ConvNextLayer(nn.Module):
    def __init__(self, dim, device=None, dtype=None, operations=None):
        super().__init__()
        self.depthwise_block = nn.Sequential(
            Transpose(), operations.Conv1d(dim, dim, 7, padding=3, groups=dim, device=device, dtype=dtype), Transpose(),
        )
        self.pointwise_block = nn.Sequential(
            operations.LayerNorm(dim, eps=1e-6, device=device, dtype=dtype),
            operations.Linear(dim, 4 * dim, device=device, dtype=dtype), nn.GELU(),
            GlobalResponseNorm(4 * dim, device=device, dtype=dtype),
            operations.Linear(4 * dim, dim, device=device, dtype=dtype),
        )

    def forward(self, x):
        return x + self.pointwise_block(self.depthwise_block(x))


class ConvNextBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, depth, device=None, dtype=None, operations=None):
        super().__init__()
        self.resampling_layer = nn.Identity()
        if in_channels != out_channels or stride > 1:
            self.resampling_layer = nn.Sequential(
                operations.LayerNorm(in_channels, eps=1e-6, device=device, dtype=dtype), Transpose(),
                operations.Conv1d(in_channels, out_channels, 2, stride=stride, device=device, dtype=dtype), Transpose(),
            )
        self.convnext_layers = nn.Sequential(*[
            ConvNextLayer(out_channels, device=device, dtype=dtype, operations=operations) for _ in range(depth)
        ])

    def forward(self, x):
        return self.convnext_layers(self.resampling_layer(x))


class Attention(nn.Module):
    def __init__(self, dim, heads, device=None, dtype=None, operations=None):
        super().__init__()
        self.heads = heads
        self.query_proj = operations.Linear(dim, dim, device=device, dtype=dtype)
        self.key_proj = operations.Linear(dim, dim, device=device, dtype=dtype)
        self.value_proj = operations.Linear(dim, dim, device=device, dtype=dtype)
        self.out_proj = operations.Linear(dim, dim, device=device, dtype=dtype)

    def forward(self, x, positions, attn):
        shape = (x.shape[0], x.shape[1], self.heads, -1)
        q = self.query_proj(x).reshape(shape).transpose(1, 2)
        k = self.key_proj(x).reshape(shape).transpose(1, 2)
        v = self.value_proj(x).reshape(shape).transpose(1, 2)
        q, k = apply_rope_split_half(q, k, positions)
        return self.out_proj(attn(q, k, v, self.heads, skip_reshape=True))


class FeedForward(nn.Module):
    def __init__(self, dim, intermediate, device=None, dtype=None, operations=None):
        super().__init__()
        self.w_1 = operations.Linear(dim, intermediate, device=device, dtype=dtype)
        self.w_2 = operations.Linear(intermediate, dim, device=device, dtype=dtype)

    def forward(self, x):
        return self.w_2(F.gelu(self.w_1(x)))


class ConvolutionModule(nn.Module):
    def __init__(self, dim, device=None, dtype=None, operations=None):
        super().__init__()
        self.layer_norm = operations.LayerNorm(dim, eps=1e-5, device=device, dtype=dtype)
        self.conv_block = nn.Sequential(
            Transpose(), operations.Conv1d(dim, dim * 2, 1, bias=False, device=device, dtype=dtype), nn.GLU(dim=1),
            operations.Conv1d(dim, dim, 31, padding=15, groups=dim, bias=False, device=device, dtype=dtype),
            nn.Sequential(Transpose(), operations.LayerNorm(dim, eps=1e-5, device=device, dtype=dtype), Transpose()),
            nn.GELU(), operations.Conv1d(dim, dim, 1, bias=False, device=device, dtype=dtype), Transpose(),
        )

    def forward(self, x):
        return self.conv_block(self.layer_norm(x))


class ConformerBlock(nn.Module):
    def __init__(self, dim, intermediate, heads, device=None, dtype=None, operations=None):
        super().__init__()
        self.ffn1_layer_norm = operations.LayerNorm(dim, eps=1e-5, device=device, dtype=dtype)
        self.ffn1 = FeedForward(dim, intermediate, device=device, dtype=dtype, operations=operations)
        self.attn_layer_norm = operations.LayerNorm(dim, eps=1e-5, device=device, dtype=dtype)
        self.attn = Attention(dim, heads, device=device, dtype=dtype, operations=operations)
        self.conv_module = ConvolutionModule(dim, device=device, dtype=dtype, operations=operations)
        self.ffn2_layer_norm = operations.LayerNorm(dim, eps=1e-5, device=device, dtype=dtype)
        self.ffn2 = FeedForward(dim, intermediate, device=device, dtype=dtype, operations=operations)
        self.final_layer_norm = operations.LayerNorm(dim, eps=1e-5, device=device, dtype=dtype)

    def forward(self, x, positions, attn):
        x = x + 0.5 * self.ffn1(self.ffn1_layer_norm(x))
        x = x + self.attn(self.attn_layer_norm(x), positions, attn)
        x = x + self.conv_module(x)
        x = x + 0.5 * self.ffn2(self.ffn2_layer_norm(x))
        return self.final_layer_norm(x)


class MERT2(nn.Module):
    def __init__(self, dim=1024, intermediate=4096, heads=16, layers=24, channels=(128, 512, 1024),
                 depths=(3, 4, 5), device=None, dtype=None, operations=None):
        super().__init__()
        self.head_dim = dim // heads
        self.feature_extractor = MelFrontend(device=device)
        channels = (128, *channels)
        self.subsampling_module = nn.Sequential(*[
            ConvNextBlock(channels[i], channels[i + 1], (1, 2, 2)[i], depths[i], device=device, dtype=dtype, operations=operations)
            for i in range(3)
        ])
        self.layers = nn.ModuleList([
            ConformerBlock(dim, intermediate, heads, device=device, dtype=dtype, operations=operations) for _ in range(layers)
        ])

    def position_embeddings(self, x):
        inverse = 1.0 / (10000 ** (torch.arange(0, self.head_dim, 2, device=x.device, dtype=torch.float32) / self.head_dim))
        # Match the released encoder's autocast outer product before sin/cos.
        angles = torch.arange(x.shape[1], device=x.device, dtype=torch.float32).to(x.dtype)[:, None] * inverse.to(x.dtype)
        cos, sin = angles.cos(), angles.sin()
        return torch.stack((cos, -sin, sin, cos), dim=-1).reshape(1, 1, x.shape[1], -1, 2, 2).float()

    def forward(self, mel, layer_weight, output_hidden_states=False):
        x = self.subsampling_module(mel)
        weights = layer_weight.to(device=x.device, dtype=x.dtype).softmax(dim=0)
        mixed = x * weights[0]
        states = [x] if output_hidden_states else None
        positions = self.position_embeddings(x)
        for weight, layer in zip(weights[1:], self.layers):
            x = layer(x, positions, attention)
            mixed = mixed + x * weight
            if output_hidden_states:
                states.append(x)
        return mixed, states
