"""Multi-frame ("window") prototype: 5-frame sliding window + flow alignment + confidence gating.

Compared with :class:`models.KeyframeMemoryBaseline` (2 references, one direction
each), this model takes:

* the degraded target frame,
* ``K`` received neighbour frames (default t-2, t-1, t+1, t+2),
* the two GOP Clean-Keys (optional),

aligns **every** reference into the target frame with a shared flow/offset head,
and fuses them with a per-pixel softmax gate so that unreliable references are
down-weighted instead of being averaged in blindly (the naive-recurrence
experiment showed that bad references cost 1.76 dB).

Fusion happens at the 1/4-resolution level (same level the single-reference
model uses); the 1/2-resolution alignment is deliberately omitted to keep the
prototype affordable on one GPU.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from models import FlowFeatureAlign, PyramidDecoder, PyramidEncoder, ResidualBlock


class WindowWarpNet(nn.Module):
    def __init__(
        self,
        base: int = 32,
        meta_dim: int = 10,
        num_neighbors: int = 4,
        num_keys: int = 2,
        with_heads: bool = True,
    ):
        super().__init__()
        self.num_references = num_neighbors + num_keys
        c1, c2, c3 = base, base * 2, base * 4
        self.target_encoder = PyramidEncoder(1, base)
        # One shared encoder for every reference keeps parameters and cost low.
        self.reference_encoder = PyramidEncoder(1, base)
        self.align = FlowFeatureAlign(c3)
        self.memory = nn.Sequential(
            nn.Conv2d(c3 * 2, c3, 1),
            nn.GELU(),
            ResidualBlock(c3),
        )
        # Per-reference prior (learned) plus a metadata-driven scale, so the gate
        # can express "near neighbours are usually better than far Keys".
        self.reference_bias = nn.Parameter(torch.zeros(self.num_references))
        self.meta_gate = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.GELU(),
            nn.Linear(64, self.num_references),
        )
        self.decoder = PyramidDecoder(base)
        if with_heads:
            self.uncertainty_head = nn.Conv2d(c1, 1, 3, padding=1)

    def forward(
        self,
        noisy: torch.Tensor,
        neighbors: torch.Tensor,
        keys: torch.Tensor | None,
        meta: torch.Tensor,
        restored: torch.Tensor | None = None,
        return_flows: bool = False,
    ) -> dict[str, torch.Tensor]:
        # ``restored`` is accepted for signature compatibility with window v3; v1
        # does not use the single-frame restoration as an input.
        del restored
        t1, t2, t3 = self.target_encoder(noisy)
        references: list[torch.Tensor] = []
        batch = noisy.shape[0]
        for index in range(neighbors.shape[1]):
            references.append(neighbors[:, index])
        if keys is not None and keys.shape[1] > 0:
            for index in range(keys.shape[1]):
                references.append(keys[:, index])

        aligned: list[torch.Tensor] = []
        similarity: list[torch.Tensor] = []
        for reference in references:
            _, _, r3 = self.reference_encoder(reference)
            warped = self.align(t3, r3)
            aligned.append(warped)
            similarity.append((t3 * warped).mean(dim=1, keepdim=True))

        logits = torch.cat(similarity, dim=1)  # [B, R, H/4, W/4]
        logits = logits + self.reference_bias.view(1, -1, 1, 1)
        logits = logits + self.meta_gate(meta).view(batch, -1, 1, 1)
        weights = torch.softmax(logits, dim=1)
        # Reliability: how concentrated the gate is (1 = single reference trusted).
        reliability = weights.max(dim=1, keepdim=True).values

        memory = torch.zeros_like(t3)
        for index, warped in enumerate(aligned):
            memory = memory + weights[:, index : index + 1] * warped

        fused = self.memory(torch.cat([t3, t3 + memory], dim=1))
        d1 = self.decoder.forward_features(fused, t2, t1)
        restored = torch.clamp(noisy + self.decoder.head(d1), 0.0, 1.0)
        output = {
            "restored": restored,
            "reference_weights": weights.mean(dim=(2, 3)),
            "reliability": reliability.mean(),
        }
        if hasattr(self, "uncertainty_head"):
            output["uncertainty"] = F.softplus(self.uncertainty_head(d1))
        return output


def build_window_model(base: int = 32, num_neighbors: int = 4, num_keys: int = 2) -> WindowWarpNet:
    return WindowWarpNet(base=base, num_neighbors=num_neighbors, num_keys=num_keys)
