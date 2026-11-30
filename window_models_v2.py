"""Window prototype v2: restored neighbours + calibrated reliability gate + 1/2-scale fusion.

Differences from :class:`window_models.WindowWarpNet` (v1):

1. **Restored neighbours.** The window is read from a pre-generated cache of
   single-reference restorations (``build_restored_cache.py``), so the model
   averages ~24 dB frames instead of ~15 dB ones at -70 dB.
2. **Calibrated reliability gate.** Each reference produces three evidence
   channels — similarity, absolute disagreement, and channel variance of the
   warped feature — which a small CNN turns into a per-pixel logit. A gate that
   can see the local evidence can reject a noisy reference instead of trusting a
   raw inner product.
3. **1/2-scale fusion.** Aligned 1/2-resolution features are gated with the same
   weights (upsampled) and injected into the decoder skip, not just at 1/4.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from models import FlowFeatureAlign, PyramidDecoder, PyramidEncoder, ResidualBlock


class WindowWarpNetV2(nn.Module):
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
        self.reference_encoder = PyramidEncoder(1, base)
        self.align3 = FlowFeatureAlign(c3)
        self.align2 = FlowFeatureAlign(c2)
        # Evidence CNN: [similarity, |t-w|, var(w)] -> 1 logit per reference pixel.
        self.gate = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 1, 3, padding=1),
        )
        self.reference_bias = nn.Parameter(torch.zeros(self.num_references))
        self.meta_gate = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.GELU(),
            nn.Linear(64, self.num_references),
        )
        self.fusion3 = nn.Sequential(
            nn.Conv2d(c3 * 2, c3, 1),
            nn.GELU(),
            ResidualBlock(c3),
        )
        self.fusion2 = nn.Sequential(
            nn.Conv2d(c2 * 2, c2, 1),
            nn.GELU(),
            ResidualBlock(c2),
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
        # ``restored`` is accepted for signature compatibility with window v3; v2
        # does not use the single-frame restoration as an input.
        del restored
        t1, t2, t3 = self.target_encoder(noisy)
        references: list[torch.Tensor] = [neighbors[:, index] for index in range(neighbors.shape[1])]
        if keys is not None and keys.shape[1] > 0:
            references.extend(keys[:, index] for index in range(keys.shape[1]))

        aligned3: list[torch.Tensor] = []
        aligned2: list[torch.Tensor] = []
        logits: list[torch.Tensor] = []
        for reference in references:
            _, r2, r3 = self.reference_encoder(reference)
            warped3 = self.align3(t3, r3)
            warped2 = self.align2(t2, r2)
            aligned3.append(warped3)
            aligned2.append(warped2)
            similarity = (t3 * warped3).mean(dim=1, keepdim=True)
            disagreement = (t3 - warped3).abs().mean(dim=1, keepdim=True)
            variance = warped3.var(dim=1, keepdim=True)
            logits.append(self.gate(torch.cat([similarity, disagreement, variance], dim=1)))

        stacked = torch.cat(logits, dim=1)  # [B, R, H/4, W/4]
        stacked = stacked + self.reference_bias.view(1, -1, 1, 1)
        stacked = stacked + self.meta_gate(meta).view(meta.shape[0], -1, 1, 1)
        weights = torch.softmax(stacked, dim=1)

        memory3 = torch.zeros_like(t3)
        memory2 = torch.zeros_like(t2)
        for index in range(len(references)):
            weight3 = weights[:, index : index + 1]
            memory3 = memory3 + weight3 * aligned3[index]
            weight2 = F.interpolate(weight3, size=t2.shape[-2:], mode="bilinear", align_corners=False)
            memory2 = memory2 + weight2 * aligned2[index]

        fused = self.fusion3(torch.cat([t3, t3 + memory3], dim=1))
        d2 = self.decoder.up2(fused) + t2 + self.fusion2(torch.cat([t2, t2 + memory2], dim=1))
        d1 = self.decoder.up1(d2) + t1
        restored = torch.clamp(noisy + self.decoder.head(d1), 0.0, 1.0)
        output = {
            "restored": restored,
            "reference_weights": weights.mean(dim=(2, 3)),
            "reliability": weights.max(dim=1, keepdim=True).values.mean(),
        }
        if hasattr(self, "uncertainty_head"):
            output["uncertainty"] = F.softplus(self.uncertainty_head(d1))
        return output


def build_window_model_v2(base: int = 32, num_neighbors: int = 4, num_keys: int = 2) -> WindowWarpNetV2:
    return WindowWarpNetV2(base=base, num_neighbors=num_neighbors, num_keys=num_keys)
