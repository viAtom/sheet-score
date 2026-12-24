"""SheetSage2 model wrapper: load the merged safetensors checkpoint, transcribe audio to ABC."""

from __future__ import annotations

import torch

from .audio import resample
from .constants import SAMPLE_RATE
from .ops import ops
from .sheetsage2 import SheetSage2
from .sheetsage2_abc import events_to_abc


class SheetSage2Model:
    """SheetSage2 weights loaded from the merged BF16 safetensors checkpoint."""

    def __init__(self, model: SheetSage2, device: str | torch.device = "cuda"):
        self.model = model.eval().to(device)
        self.device = torch.device(device)

    @classmethod
    def from_file(cls, path: str, device: str | torch.device | None = None) -> "SheetSage2Model":
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        from safetensors.torch import load_file

        sd = load_file(path)
        model = SheetSage2(
            dim=512, intermediate=2048, heads=8, layers=6, max_tokens=5120,
            mert_config={"dim": 1024, "intermediate": 4096, "heads": 16, "layers": 24},
            device="cpu", dtype=torch.bfloat16, operations=ops,
        )
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing={list(missing)[:5]} unexpected={list(unexpected)[:5]}")
        model = model.to(dtype=torch.bfloat16)
        return cls(model, device)

    def transcribe(self, waveform, sample_rate: int, melody_only: bool = False) -> str:
        """waveform: [channels, samples] torch tensor or numpy array; returns ABC text."""
        wav = torch.as_tensor(waveform)
        if wav.ndim == 1:
            wav = wav[None]
        wav = wav.float()
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        wav = resample(wav, sample_rate, SAMPLE_RATE).to(self.device)
        with torch.no_grad():
            events = self.model.transcribe(wav)
        return events_to_abc(events, wav.shape[-1] / SAMPLE_RATE, melody_only=melody_only)
