"""Window v3-joint: learn alignment and fusion end to end with occlusion masks.

Motivation (2026-11-29): the offline Farneback cache works, but a FlowNet trained
only with photometric supervision produced plausible-but-wrong warps that the
gate could not reject (v3 on that cache was 0.70 dB worse). The fix attempted
here is to

1. **jointly train** the alignment network with the fusion network, so the flow
   is optimised for the restoration objective, not for warp MSE alone, and
2. give the gate an **occlusion / consistency mask**: a forward-backward flow
   consistency term ``exp(-|f + warp(b, f)| / tau)`` that is small exactly where
   the match is ambiguous (disocclusion, occlusion, textureless regions).

Inputs are the *unaligned* restored neighbours and clean Key frames, so no
pre-aligned cache is needed. The flow network is initialised from the
photometrically pretrained checkpoint.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from flow_models import FlowNet, upsample_flow, warp_with_flow
from models import FlowFeatureAlign, PyramidDecoder, PyramidEncoder, ResidualBlock


class WindowWarpNetV3J(nn.Module):
    def __init__(
        self,
        base: int = 32,
        meta_dim: int = 10,
        num_neighbors: int = 4,
        num_keys: int = 2,
        with_heads: bool = True,
        flow_base: int = 24,
        flow_downsample: int = 2,
        confidence_tau: float = 0.08,
        consistency_tau: float = 1.0,
    ):
        super().__init__()
        self.num_references = num_neighbors + num_keys
        self.confidence_tau = confidence_tau
        self.consistency_tau = consistency_tau
        self.flow_downsample = flow_downsample
        c1, c2, c3 = base, base * 2, base * 4
        self.target_encoder = PyramidEncoder(2, base)
        self.reference_encoder = PyramidEncoder(1, base)
        self.flow = FlowNet(flow_base)
        self.align3 = FlowFeatureAlign(c3)
        self.align2 = FlowFeatureAlign(c2)
        self.align1 = FlowFeatureAlign(c1)
        # evidence: similarity, disagreement, variance, photometric confidence, occlusion mask
        self.gate = nn.Sequential(
            nn.Conv2d(5, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 1, 3, padding=1),
        )
        self.reference_bias = nn.Parameter(torch.zeros(self.num_references))
        self.meta_gate = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.GELU(),
            nn.Linear(64, self.num_references),
        )
        self.fusion3 = nn.Sequential(nn.Conv2d(c3 * 2, c3, 1), nn.GELU(), ResidualBlock(c3))
        self.fusion2 = nn.Sequential(nn.Conv2d(c2 * 2, c2, 1), nn.GELU(), ResidualBlock(c2))
        self.fusion1 = nn.Sequential(nn.Conv2d(c1 * 2, c1, 1), nn.GELU(), ResidualBlock(c1))
        self.decoder = PyramidDecoder(base)
        if with_heads:
            self.uncertainty_head = nn.Conv2d(c1, 1, 3, padding=1)

    def load_flow_checkpoint(self, path: str) -> None:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        self.flow.load_state_dict(checkpoint["model"])

    def _predict_flow(self, target: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """Flow at 1/2 resolution in full-resolution pixel units.

        With ``flow_downsample > 1`` the flow network runs on a downsampled pair
        (4x cheaper); the flow is rescaled and upsampled back to 1/2 resolution.
        """
        if self.flow_downsample <= 1:
            return self.flow(target, reference)["flow2"]
        small_target = F.interpolate(target, scale_factor=1.0 / self.flow_downsample, mode="area")
        small_reference = F.interpolate(reference, scale_factor=1.0 / self.flow_downsample, mode="area")
        flow_small = self.flow(small_target, small_reference)["flow2"]
        flow_half = F.interpolate(
            flow_small, size=(target.shape[-2] // 2, target.shape[-1] // 2), mode="bilinear", align_corners=False
        )
        return flow_half * self.flow_downsample

    def _occlusion(self, target: torch.Tensor, reference: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward/backward flow and a consistency mask at 1/2 resolution."""
        forward = self._predict_flow(target, reference)
        backward = self._predict_flow(reference, target)
        # warp the backward flow onto the target grid (half-resolution displacement)
        backward_at_target = warp_with_flow(backward, forward * 0.5)
        consistency = (forward + backward_at_target).abs().mean(dim=1, keepdim=True)
        mask = torch.exp(-consistency / self.consistency_tau)
        return forward, mask

    def forward(
        self,
        noisy: torch.Tensor,
        neighbors: torch.Tensor,
        keys: torch.Tensor | None,
        meta: torch.Tensor,
        restored: torch.Tensor | None = None,
        return_flows: bool = False,
        consistency_refs: int = 2,
    ) -> dict[str, torch.Tensor]:
        if restored is None:
            restored = noisy
        t1, t2, t3 = self.target_encoder(torch.cat([noisy, restored], dim=1))
        references: list[torch.Tensor] = [neighbors[:, index] for index in range(neighbors.shape[1])]
        if keys is not None and keys.shape[1] > 0:
            references.extend(keys[:, index] for index in range(keys.shape[1]))

        aligned1: list[torch.Tensor] = []
        aligned2: list[torch.Tensor] = []
        aligned3: list[torch.Tensor] = []
        flows: list[torch.Tensor] = []
        logits: list[torch.Tensor] = []
        for index, reference in enumerate(references):
            if index < consistency_refs:
                flow2, occlusion2 = self._occlusion(restored, reference)
            else:
                # cheaper: no backward pass for the far neighbours / Keys
                flow2 = self._predict_flow(restored, reference)
                occlusion2 = torch.ones_like(flow2[:, :1])
            flows.append(flow2)
            flow_full = upsample_flow(flow2.float(), noisy.shape[-2:])
            warped_image = warp_with_flow(reference, flow_full)
            r1, r2, r3 = self.reference_encoder(warped_image)
            warped1 = self.align1(t1, r1)
            warped2 = self.align2(t2, r2)
            warped3 = self.align3(t3, r3)
            aligned1.append(warped1)
            aligned2.append(warped2)
            aligned3.append(warped3)
            similarity = (t3 * warped3).mean(dim=1, keepdim=True)
            disagreement = (t3 - warped3).abs().mean(dim=1, keepdim=True)
            variance = warped3.var(dim=1, keepdim=True)
            confidence = torch.exp(-F.avg_pool2d((warped_image - noisy).abs(), 4) / self.confidence_tau)
            # the gate works at 1/4 resolution, like t3
            occlusion4 = F.avg_pool2d(occlusion2, 2)
            logits.append(
                self.gate(
                    torch.cat([similarity, disagreement, variance, confidence, occlusion4], dim=1)
                )
            )

        stacked = torch.cat(logits, dim=1)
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
        d1 = self.decoder.up1(d2) + t1 + self.fusion1(torch.cat([t1, t1 + memory1], dim=1))
        output = {
            "restored": torch.clamp(noisy + self.decoder.head(d1), 0.0, 1.0),
            "reference_weights": weights.mean(dim=(2, 3)),
            "reliability": weights.max(dim=1, keepdim=True).values.mean(),
        }
        if return_flows:
            output["flows"] = flows
        if hasattr(self, "uncertainty_head"):
            output["uncertainty"] = F.softplus(self.uncertainty_head(d1))
        return output


def build_window_model_v3j(
    base: int = 32,
    num_neighbors: int = 4,
    num_keys: int = 2,
    with_heads: bool = True,
) -> WindowWarpNetV3J:
    return WindowWarpNetV3J(base=base, num_neighbors=num_neighbors, num_keys=num_keys, with_heads=with_heads)
