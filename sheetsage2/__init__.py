"""Standalone SheetSage2: audio -> ABC score, pure PyTorch (no ComfyUI required).

Usage:
    from sheetsage2 import SheetSage2Model
    model = SheetSage2Model.from_file("models/sheetsage2_bf16.safetensors")
    abc = model.transcribe(waveform, sample_rate)   # waveform: torch [channels, samples] or numpy

`constants.py` is importable without torch; `SheetSage2Model` is loaded lazily.
"""

from __future__ import annotations

from .constants import MODEL_SHA256, MODEL_SIZE, MODEL_URL, SAMPLE_RATE

__all__ = ["MODEL_URL", "MODEL_SHA256", "MODEL_SIZE", "SAMPLE_RATE", "SheetSage2Model"]


def __getattr__(name):
    if name == "SheetSage2Model":
        from .model import SheetSage2Model
        return SheetSage2Model
    raise AttributeError(name)
