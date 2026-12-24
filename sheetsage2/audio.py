"""Audio resampling (sinc interpolation), adapted from TorchAudio (BSD-2-Clause)."""

import math

import numpy as np
import torch
import torch.nn.functional as F


def resample(waveform, orig_freq, new_freq, lowpass_filter_width=6, rolloff=0.99,
             resampling_method="sinc_interp_hann", beta=None):
    """Bandlimited sinc resampling along the last dimension, on the input device."""
    if orig_freq <= 0 or new_freq <= 0:
        raise ValueError("Sample rates must be positive")
    if orig_freq == new_freq:
        return waveform
    if int(orig_freq) != orig_freq or int(new_freq) != new_freq:
        raise ValueError("Sample rates must be integers")
    if not waveform.is_floating_point():
        raise TypeError("Audio waveforms must be floating point")
    if lowpass_filter_width <= 0:
        raise ValueError("Lowpass filter width must be positive")

    divisor = math.gcd(int(orig_freq), int(new_freq))
    orig_freq = int(orig_freq) // divisor
    new_freq = int(new_freq) // divisor
    base_freq = min(orig_freq, new_freq) * rolloff
    width = math.ceil(lowpass_filter_width * orig_freq / base_freq)
    idx = torch.arange(-width, width + orig_freq, dtype=waveform.dtype, device=waveform.device)[None, None] / orig_freq
    t = torch.arange(0, -new_freq, -1, dtype=waveform.dtype, device=waveform.device)[:, None, None] / new_freq + idx
    t = (t * base_freq).clamp_(-lowpass_filter_width, lowpass_filter_width)
    if resampling_method == "sinc_interp_hann":
        window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    elif resampling_method == "sinc_interp_kaiser":
        beta = torch.tensor(14.769656459379492 if beta is None else beta, device=waveform.device)
        window = torch.i0(beta * torch.sqrt(1 - (t / lowpass_filter_width) ** 2)) / torch.i0(beta)
    else:
        raise ValueError(f"Unknown resampling method: {resampling_method}")
    t *= math.pi
    kernel = torch.where(t == 0, 1.0, t.sin() / t)
    kernel *= window * (base_freq / orig_freq)

    shape = waveform.shape
    length = shape[-1]
    waveform = waveform.reshape(-1, length)
    waveform = F.pad(waveform, (width, width + orig_freq))
    output = F.conv1d(waveform[:, None], kernel, stride=orig_freq)
    output = output.transpose(1, 2).reshape(waveform.shape[0], -1)
    # Match TorchAudio's float32 rounding to preserve existing output lengths.
    target_length = math.ceil(np.float32(new_freq * length / orig_freq))
    output = output[..., :target_length]
    return output.reshape(*shape[:-1], output.shape[-1])
