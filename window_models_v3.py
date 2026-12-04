"""Window prototype v3: pre-aligned references + full-resolution fusion.

Motivation (measured on wireless, 2026-11-28):

* the reference branch of v2 is limited by **motion**, not by reference quality:
  with perfect *unaligned* clean neighbours it only reaches 29.33 dB, while the
  same weights with the target itself as reference reach 31.47 dB;
* warping the references offline with Farneback flow estimated from the
  single-frame *restored* target raises the warped-reference PSNR from ~20 dB
  (unaligned) to 26.5 dB, and feeding those pre-aligned references to the
  *existing* v2 weights already gained +0.64 dB (28.920 -> 29.560).

v3 therefore removes the main burden from the network:

1. **Inputs**: the noisy target, its single-frame restoration (a strong prior)
   and 4+2 *pre-warped* references from ``build_warped_reference_cache.py``.
2. **Light residual alignment** at 1/4, 1/2 and 1/1 (the offline warp is already
   close, so the aligners only correct the residual).
3. **Calibrated gate with a photometric-confidence channel** (similarity,
   disagreement, variance, and exp(-|warped - noisy|/tau)).
4. **Fusion at 1/1, 1/2 and 1/4**, so fine detail from the aligned references
   reaches the output instead of being averaged away at 1/4 resolution.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from models import FlowFeatureAlign, PyramidDecoder, PyramidEncoder, ResidualBlock


class WindowWarpNetV3(nn.Module):
    def __init__(
        self,
        base: int = 32,
        meta_dim: int = 10,
        num_neighbors: int = 4,
        num_keys: int = 2,
        with_heads: bool = True,
        confidence_tau: float = 0.08,
        use_film: bool = False,
    ):
        super().__init__()
        self.num_references = num_neighbors + num_keys
        self.confidence_tau = confidence_tau
        self.use_film = use_film
        c1, c2, c3 = base, base * 2, base * 4
        # the target encoder sees the noisy frame and its single-frame restoration
        self.target_encoder = PyramidEncoder(2, base)
        self.reference_encoder = PyramidEncoder(1, base)
        self.align3 = FlowFeatureAlign(c3)
        self.align2 = FlowFeatureAlign(c2)
        self.align1 = FlowFeatureAlign(c1)
        # evidence: similarity, disagreement, warped variance, photometric confidence
        self.gate = nn.Sequential(
            nn.Conv2d(4, 16, 3, padding=1),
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
        self.fusion1 = nn.Sequential(
            nn.Conv2d(c1 * 2, c1, 1),
            nn.GELU(),
            ResidualBlock(c1),
        )
        self.decoder = PyramidDecoder(base)
        if with_heads:
            self.uncertainty_head = nn.Conv2d(c1, 1, 3, padding=1)
        if use_film:
            # condition modulation: meta -> per-scale (gamma, beta), identity at init
            self.film_trunk = nn.Sequential(nn.Linear(meta_dim, 64), nn.GELU())
            self.film1 = nn.Linear(64, 2 * c1)
            self.film2 = nn.Linear(64, 2 * c2)
            self.film3 = nn.Linear(64, 2 * c3)
            for layer in (self.film1, self.film2, self.film3):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(
        self,
        noisy: torch.Tensor,
        neighbors: torch.Tensor,
        keys: torch.Tensor | None,
        meta: torch.Tensor,
        restored: torch.Tensor | None = None,
        return_flows: bool = False,
    ) -> dict[str, torch.Tensor]:
        if restored is None:
            restored = noisy
        t1, t2, t3 = self.target_encoder(torch.cat([noisy, restored], dim=1))
        if self.use_film:
            h = self.film_trunk(meta)
            gamma1, beta1 = self.film1(h).chunk(2, dim=1)
            gamma2, beta2 = self.film2(h).chunk(2, dim=1)
            gamma3, beta3 = self.film3(h).chunk(2, dim=1)
            t1 = t1 * (1.0 + gamma1[:, :, None, None]) + beta1[:, :, None, None]
            t2 = t2 * (1.0 + gamma2[:, :, None, None]) + beta2[:, :, None, None]
            t3 = t3 * (1.0 + gamma3[:, :, None, None]) + beta3[:, :, None, None]
        references: list[torch.Tensor] = [neighbors[:, index] for index in range(neighbors.shape[1])]
        if keys is not None and keys.shape[1] > 0:
            references.extend(keys[:, index] for index in range(keys.shape[1]))

        aligned1: list[torch.Tensor] = []
        aligned2: list[torch.Tensor] = []
        aligned3: list[torch.Tensor] = []
        logits: list[torch.Tensor] = []
        for reference in references:
            r1, r2, r3 = self.reference_encoder(reference)
            warped1 = self.align1(t1, r1)
            warped2 = self.align2(t2, r2)
            warped3 = self.align3(t3, r3)
            aligned1.append(warped1)
            aligned2.append(warped2)
            aligned3.append(warped3)
            similarity = (t3 * warped3).mean(dim=1, keepdim=True)
            disagreement = (t3 - warped3).abs().mean(dim=1, keepdim=True)
            variance = warped3.var(dim=1, keepdim=True)
            # photometric confidence at 1/4 resolution: where does the aligned
            # reference agree with the observation?
            confidence = torch.exp(
                -F.avg_pool2d((reference - noisy).abs(), 4) / self.confidence_tau
            )
            logits.append(self.gate(torch.cat([similarity, disagreement, variance, confidence], dim=1)))

        stacked = torch.cat(logits, dim=1)  # [B, R, H/4, W/4]
        stacked = stacked + self.reference_bias.view(1, -1, 1, 1)
        stacked = stacked + self.meta_gate(meta).view(meta.shape[0], -1, 1, 1)
        weights = torch.softmax(stacked, dim=1)

        memory1 = torch.zeros_like(t1)
        memory2 = torch.zeros_like(t2)
        memory3 = torch.zeros_like(t3)
        for index in range(len(references)):
            weight3 = weights[:, index : index + 1]
            memory3 = memory3 + weight3 * aligned3[index]
            weight2 = F.interpolate(weight3, size=t2.shape[-2:], mode="bilinear", align_corners=False)
            memory2 = memory2 + weight2 * aligned2[index]
            weight1 = F.interpolate(weight3, size=t1.shape[-2:], mode="bilinear", align_corners=False)
            memory1 = memory1 + weight1 * aligned1[index]

        fused = self.fusion3(torch.cat([t3, t3 + memory3], dim=1))
        d2 = self.decoder.up2(fused) + t2 + self.fusion2(torch.cat([t2, t2 + memory2], dim=1))
        d1 = (
            self.decoder.up1(d2)
            + t1
            + self.fusion1(torch.cat([t1, t1 + memory1], dim=1))
        )
        out = torch.clamp(noisy + self.decoder.head(d1), 0.0, 1.0)
        output = {
            "restored": out,
            "reference_weights": weights.mean(dim=(2, 3)),
            "reliability": weights.max(dim=1, keepdim=True).values.mean(),
        }
        if hasattr(self, "uncertainty_head"):
            output["uncertainty"] = F.softplus(self.uncertainty_head(d1))
        return output


def build_window_model_v3(
    base: int = 32,
    num_neighbors: int = 4,
    num_keys: int = 2,
    with_heads: bool = True,
    use_film: bool = False,
) -> WindowWarpNetV3:
    return WindowWarpNetV3(
        base=base,
        num_neighbors=num_neighbors,
        num_keys=num_keys,
        with_heads=with_heads,
        use_film=use_film,
    )
