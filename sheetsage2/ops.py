"""Minimal layer namespace used by the standalone SheetSage2 model."""
from torch import nn


class _Embedding(nn.Embedding):
    def forward(self, input, out_dtype=None):
        out = nn.functional.embedding(
            input, self.weight, self.padding_idx, self.max_norm,
            self.norm_type, self.scale_grad_by_freq, self.sparse,
        )
        return out if out_dtype is None else out.to(out_dtype)


class ops:
    Linear = nn.Linear
    LayerNorm = nn.LayerNorm
    Embedding = _Embedding
    Conv1d = nn.Conv1d
