"""Networks for the measured analog backscatter data.

Two data-specific adaptations that the synthetic MetaIoT models did not need:

1. **Rate and layout conditioning.**  The five pixel rates differ by a factor of
   five in effective blur, and the link has deterministic row/group structure
   (12 protocol groups of 20 rows, serpentine scan whose causal direction flips
   on odd rows).  Every input therefore carries a rate scalar plus four layout
   planes: normalised row, normalised column, group id (row // 20) and row
   parity.  A FiLM head driven by the 12-D metadata modulates each pyramid
   level, so one model can cover all rates instead of five separate models.

2. **Source-aware reference gating.**  Clean Keyframes and analog neighbours
   are not interchangeable: a Key is sharp but temporally distant, a neighbour
   is at the same instant plus one frame but carries the same low-pass.  The
   gate receives a source one-hot, and its photometric-confidence channel
   compares a Key against the single-frame prior while a neighbour is compared
   against the noisy observation itself (an unaligned clean Key against the raw
   observation would look "wrong" merely because the link blurs the target).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from analog_data import META_DIM
from flow_models import warp_with_flow
from models import FlowFeatureAlign, PyramidDecoder, PyramidEncoder, ResidualBlock
from nafnet import NAFNetBaseline

POSITION_CHANNELS = 5  # rate, y, x, group, row parity


def position_channels(
    height: int,
    width: int,
    meta: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Constant conditioning planes shared by all samples of a batch."""
    batch = meta.shape[0]
    rate = meta[:, 4].view(batch, 1, 1, 1)
    yy = torch.arange(height, device=device, dtype=dtype).view(1, 1, height, 1)
    xx = torch.arange(width, device=device, dtype=dtype).view(1, 1, 1, width)
    y = yy / float(max(height - 1, 1))
    x = xx / float(max(width - 1, 1))
    # 12 protocol groups, 20 image rows each -> group identity plane
    group = torch.div(yy, 20, rounding_mode="floor") / 11.0
    parity = torch.remainder(yy, 2.0)
    ones_hw = torch.ones((1, 1, height, width), device=device, dtype=dtype)
    return torch.cat(
        [
            rate * ones_hw,
            y.expand(batch, 1, height, width),
            x.expand(batch, 1, height, width),
            group.expand(batch, 1, height, width),
            parity.expand(batch, 1, height, width),
        ],
        dim=1,
    )


def _film(feature: torch.Tensor, layer: nn.Linear, meta: torch.Tensor) -> torch.Tensor:
    gamma_beta = layer(meta)
    gamma, beta = gamma_beta.chunk(2, dim=1)
    return feature * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]


class AnalogNAFNet(NAFNetBaseline):
    """Single-frame restoration conditioned on rate/layout/position."""

    def __init__(self, width: int = 32, meta_dim: int = META_DIM):
        super().__init__(width=width, in_channels=1 + POSITION_CHANNELS)
        self.meta_dim = meta_dim
        self.film = nn.ModuleList(
            [nn.Linear(meta_dim, 2 * ch) for ch in (width, width * 2, width * 4)]
        )
        for layer in self.film:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(
        self,
        noisy: torch.Tensor,
        neighbors: torch.Tensor | None = None,
        keys: torch.Tensor | None = None,
        meta: torch.Tensor | None = None,
        prior: torch.Tensor | None = None,
        ref_masks: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if meta is None:
            meta = torch.zeros(noisy.shape[0], self.meta_dim, device=noisy.device)
        position = position_channels(
            noisy.shape[-2], noisy.shape[-1], meta, noisy.device, noisy.dtype
        )
        x = self.intro(torch.cat([noisy, position], dim=1))

        enc1 = _film(self.encoders[0](x), self.film[0], meta)
        x = self.downs[0](enc1)
        enc2 = _film(self.encoders[1](x), self.film[1], meta)
        x = self.downs[1](enc2)
        x = _film(self.encoders[2](x), self.film[2], meta)
        x = self.middle(x)

        x = self.ups[0](x)
        x = x + enc2
        x = self.decoders[0](x)
        x = self.ups[1](x)
        x = x + enc1
        x = self.decoders[1](x)
        x = self.decoders[2](x)
        restored = torch.clamp(noisy + self.ending(x), 0.0, 1.0)
        return {"restored": restored}


class AnalogWindowV3(nn.Module):
    """Multi-reference fusion for analog frames (pre-aligned Keys + neighbours)."""

    def __init__(
        self,
        base: int = 32,
        meta_dim: int = META_DIM,
        num_neighbors: int = 2,
        num_keys: int = 2,
        with_heads: bool = True,
        confidence_tau: float = 0.08,
        use_occlusion: bool = False,
        joint_flow: bool = False,
    ):
        super().__init__()
        self.num_references = num_neighbors + num_keys
        self.use_occlusion = bool(use_occlusion)
        self.joint_flow = bool(joint_flow)
        self.max_flow = 6.0
        self.confidence_tau = confidence_tau
        c1, c2, c3 = base, base * 2, base * 4
        # target sees [noisy, prior, rate, y, x, group, parity]
        self.target_encoder = PyramidEncoder(2 + POSITION_CHANNELS, base)
        self.reference_encoder = PyramidEncoder(1, base)
        self.align3 = FlowFeatureAlign(c3)
        self.align2 = FlowFeatureAlign(c2)
        self.align1 = FlowFeatureAlign(c1)
        # evidence: similarity, disagreement, variance, photometric confidence,
        # source one-hot (Key vs neighbour)
        gate_channels = 7 if self.use_occlusion else 6
        self.gate = nn.Sequential(
            nn.Conv2d(gate_channels, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 1, 3, padding=1),
        )
        if self.joint_flow:
            self.flow_head = nn.Sequential(
                nn.Conv2d(2, 16, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(16, 2, 3, padding=1),
            )
            nn.init.zeros_(self.flow_head[-1].weight)
            nn.init.zeros_(self.flow_head[-1].bias)
        self.reference_bias = nn.Parameter(torch.zeros(self.num_references))
        self.meta_gate = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.GELU(),
            nn.Linear(64, self.num_references),
        )
        self.film = nn.ModuleList(
            [nn.Linear(meta_dim, 2 * ch) for ch in (c1, c2, c3)]
        )
        for layer in self.film:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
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

    def forward(
        self,
        noisy: torch.Tensor,
        neighbors: torch.Tensor,
        keys: torch.Tensor | None,
        meta: torch.Tensor,
        prior: torch.Tensor | None = None,
        ref_masks: torch.Tensor | None = None,
        return_flows: bool = False,
    ) -> dict[str, torch.Tensor]:
        if prior is None:
            prior = noisy
        position = position_channels(
            noisy.shape[-2], noisy.shape[-1], meta, noisy.device, noisy.dtype
        )
        t1, t2, t3 = self.target_encoder(torch.cat([noisy, prior, position], dim=1))
        t1 = _film(t1, self.film[0], meta)
        t2 = _film(t2, self.film[1], meta)
        t3 = _film(t3, self.film[2], meta)

        num_neighbors = neighbors.shape[1]
        references = [neighbors[:, index] for index in range(num_neighbors)]
        if keys is not None and keys.shape[1] > 0:
            references.extend(keys[:, index] for index in range(keys.shape[1]))

        aligned1: list[torch.Tensor] = []
        aligned2: list[torch.Tensor] = []
        aligned3: list[torch.Tensor] = []
        logits: list[torch.Tensor] = []
        flows: list[torch.Tensor] = []
        warped_references: list[torch.Tensor] = []
        for index, reference in enumerate(references):
            is_key = index >= num_neighbors
            aligned_reference = reference
            if self.joint_flow:
                flow = torch.tanh(self.flow_head(torch.cat([prior, reference], dim=1))) * self.max_flow
                aligned_reference = warp_with_flow(reference, flow)
                flows.append(flow)
                warped_references.append(aligned_reference)
            r1, r2, r3 = self.reference_encoder(aligned_reference)
            r1 = _film(r1, self.film[0], meta)
            r2 = _film(r2, self.film[1], meta)
            r3 = _film(r3, self.film[2], meta)
            warped1 = self.align1(t1, r1)
            warped2 = self.align2(t2, r2)
            warped3 = self.align3(t3, r3)
            aligned1.append(warped1)
            aligned2.append(warped2)
            aligned3.append(warped3)
            similarity = (t3 * warped3).mean(dim=1, keepdim=True)
            disagreement = (t3 - warped3).abs().mean(dim=1, keepdim=True)
            variance = warped3.var(dim=1, keepdim=True)
            # A clean Key is compared with the single-frame prior (the noisy
            # target differs from it by the link distortion itself); an analog
            # neighbour is compared with the observation.
            anchor = prior if is_key else noisy
            confidence = torch.exp(
                -F.avg_pool2d((aligned_reference - anchor).abs(), 4) / self.confidence_tau
            )
            source = similarity.new_full(similarity.shape, 1.0 if is_key else 0.0)
            evidence = [similarity, disagreement, variance, confidence, source, 1.0 - source]
            if self.use_occlusion:
                if ref_masks is not None:
                    occlusion = ref_masks[:, index].to(torch.float32) / 255.0
                else:
                    occlusion = torch.ones_like(similarity)
                evidence.append(occlusion)
            logits.append(self.gate(torch.cat(evidence, dim=1)))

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
        d1 = (
            self.decoder.up1(d2)
            + t1
            + self.fusion1(torch.cat([t1, t1 + memory1], dim=1))
        )
        out = torch.clamp(noisy + self.decoder.head(d1), 0.0, 1.0)
        output = {
            "restored": out,
            "reference_logits": torch.cat(logits, dim=1),
            "reference_weights": weights.mean(dim=(2, 3)),
            "reliability": weights.max(dim=1, keepdim=True).values.mean(),
        }
        if self.joint_flow:
            output["flows"] = flows
            output["warped_references"] = torch.stack(warped_references, dim=1)
        if hasattr(self, "uncertainty_head"):
            output["uncertainty"] = F.softplus(self.uncertainty_head(d1))
        return output


class BurstNAFNet(NAFNetBaseline):
    """Multi-frame burst deblurrer: noisy + prior + the aligned analog neighbours.

    No Keys and no gating: the network sees all neighbour pixels early and must
    learn the multi-frame deconvolution itself, which is the direct test of whether
    the blurred neighbours carry recoverable high frequency.
    """

    def __init__(self, width: int = 32, num_neighbors: int = 4, num_keys: int = 0, meta_dim: int = META_DIM):
        super().__init__(width=width, in_channels=2 + num_neighbors + num_keys + POSITION_CHANNELS)
        self.num_neighbors = num_neighbors
        self.num_keys = num_keys

    def forward(
        self,
        noisy: torch.Tensor,
        neighbors: torch.Tensor | None = None,
        keys: torch.Tensor | None = None,
        meta: torch.Tensor | None = None,
        prior: torch.Tensor | None = None,
        ref_masks: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if prior is None:
            prior = noisy
        if meta is None:
            meta = torch.zeros(noisy.shape[0], META_DIM, device=noisy.device)
        position = position_channels(noisy.shape[-2], noisy.shape[-1], meta, noisy.device, noisy.dtype)
        references = neighbors.reshape(neighbors.shape[0], -1, neighbors.shape[-2], neighbors.shape[-1])
        if self.num_keys and keys is not None and keys.shape[1] > 0:
            references = torch.cat(
                [references, keys.reshape(keys.shape[0], -1, keys.shape[-2], keys.shape[-1])], dim=1
            )
        x = self.intro(torch.cat([noisy, prior, references, position], dim=1))
        enc1 = self.encoders[0](x)
        x = self.downs[0](enc1)
        enc2 = self.encoders[1](x)
        x = self.downs[1](enc2)
        x = self.encoders[2](x)
        x = self.middle(x)
        x = self.ups[0](x)
        x = x + enc2
        x = self.decoders[0](x)
        x = self.ups[1](x)
        x = x + enc1
        x = self.decoders[1](x)
        x = self.decoders[2](x)
        restored = torch.clamp(noisy + self.ending(x), 0.0, 1.0)
        return {"restored": restored}


class VanillaNAFNet(NAFNetBaseline):
    """Control: the original NAFNet, no rate/layout conditioning.

    Isolates how much of the prior's gain comes from the five conditioning
    planes and the FiLM modulation rather than from the NAFNet backbone.
    """

    def __init__(self, width: int = 32):
        super().__init__(width=width, in_channels=1)

    def forward(
        self,
        noisy: torch.Tensor,
        neighbors: torch.Tensor | None = None,
        keys: torch.Tensor | None = None,
        meta: torch.Tensor | None = None,
        prior: torch.Tensor | None = None,
        ref_masks: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return NAFNetBaseline.forward(self, noisy)


class AnalogPyramidBaseline(nn.Module):
    """Control: the B0-style single-frame pyramid encoder/decoder (1.24 M).

    This is the analog of the synthetic-data N0/B0 baseline used to check
    whether the stronger single-frame model (NAFNet) is what matters.
    """

    def __init__(self, base: int = 32):
        super().__init__()
        self.encoder = PyramidEncoder(1, base)
        self.decoder = PyramidDecoder(base)

    def forward(
        self,
        noisy: torch.Tensor,
        neighbors: torch.Tensor | None = None,
        keys: torch.Tensor | None = None,
        meta: torch.Tensor | None = None,
        prior: torch.Tensor | None = None,
        ref_masks: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        f1, f2, f3 = self.encoder(noisy)
        return {"restored": self.decoder(f3, f2, f1, noisy)}


class RefineNAFNet(NAFNetBaseline):
    """Second stage: refine the burst output using the GOP Keys and their agreement.

    Inputs: the stage-1 restoration, the noisy frame, the prior, the two Keys and
    their absolute differences to the stage-1 output (an explicit reliability cue),
    plus position planes. The output is a residual added to the stage-1 image.
    """

    def __init__(self, width: int = 32, num_keys: int = 2, meta_dim: int = META_DIM):
        super().__init__(
            width=width,
            in_channels=3 + 2 * num_keys + POSITION_CHANNELS,
        )
        self.num_keys = num_keys
        for module in self.ending.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.zeros_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        stage1: torch.Tensor,
        noisy: torch.Tensor,
        keys: torch.Tensor,
        meta: torch.Tensor | None = None,
        prior: torch.Tensor | None = None,
        ref_masks: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if prior is None:
            prior = noisy
        if meta is None:
            meta = torch.zeros(noisy.shape[0], META_DIM, device=noisy.device)
        batch = noisy.shape[0]
        key_images = keys.reshape(batch, -1, 1, keys.shape[-2], keys.shape[-1])
        differences = (key_images - stage1.unsqueeze(1)).abs().reshape(batch, -1, keys.shape[-2], keys.shape[-1])
        position = position_channels(noisy.shape[-2], noisy.shape[-1], meta, noisy.device, noisy.dtype)
        key_flat = key_images.reshape(batch, -1, keys.shape[-2], keys.shape[-1])
        x = self.intro(torch.cat([stage1, noisy, prior, key_flat, differences, position], dim=1))
        enc1 = self.encoders[0](x)
        x = self.downs[0](enc1)
        enc2 = self.encoders[1](x)
        x = self.downs[1](enc2)
        x = self.encoders[2](x)
        x = self.middle(x)
        x = self.ups[0](x)
        x = x + enc2
        x = self.decoders[0](x)
        x = self.ups[1](x)
        x = x + enc1
        x = self.decoders[1](x)
        x = self.decoders[2](x)
        restored = torch.clamp(stage1 + self.ending(x), 0.0, 1.0)
        return {"restored": restored, "residual": restored - stage1}


def build_analog_model(
    name: str,
    base: int = 32,
    num_neighbors: int = 2,
    num_keys: int = 2,
    use_occlusion: bool = False,
    joint_flow: bool = False,
) -> nn.Module:
    name = name.lower()
    if name == "nafnet":
        return AnalogNAFNet(width=base)
    if name in {"vanilla", "nafnet_vanilla"}:
        return VanillaNAFNet(width=base)
    if name in {"refine", "stage2"}:
        return RefineNAFNet(width=base, num_keys=num_keys or 2)
    if name in {"burst", "burst_nafnet"}:
        return BurstNAFNet(width=base, num_neighbors=num_neighbors, num_keys=0)
    if name in {"burstk", "burst_keys"}:
        return BurstNAFNet(width=base, num_neighbors=num_neighbors, num_keys=num_keys)
    if name in {"b0", "pyramid"}:
        return AnalogPyramidBaseline(base=base)
    if name in {"v3", "window_v3", "analog_v3", "v3j"}:
        return AnalogWindowV3(
            base=base,
            num_neighbors=num_neighbors,
            num_keys=num_keys,
            with_heads=True,
            use_occlusion=use_occlusion,
            joint_flow=joint_flow,
        )
    raise ValueError(f"unknown analog model {name!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)










