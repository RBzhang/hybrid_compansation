from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from nafnet import NAFNetBaseline


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class PyramidEncoder(nn.Module):
    def __init__(self, in_channels: int, base: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base, 3, padding=1),
            nn.GELU(),
            ResidualBlock(base),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(base, base * 2, 3, stride=2, padding=1),
            nn.GELU(),
            ResidualBlock(base * 2),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(base * 2, base * 4, 3, stride=2, padding=1),
            nn.GELU(),
            ResidualBlock(base * 4),
            ResidualBlock(base * 4),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f1 = self.stem(x)
        f2 = self.down1(f1)
        f3 = self.down2(f2)
        return f1, f2, f3


class PyramidDecoder(nn.Module):
    def __init__(self, base: int = 32):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 4
        self.up2 = nn.Sequential(
            nn.Conv2d(c3, c2 * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.GELU(),
            ResidualBlock(c2),
        )
        self.up1 = nn.Sequential(
            nn.Conv2d(c2, c1 * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.GELU(),
            ResidualBlock(c1),
        )
        self.head = nn.Conv2d(c1, 1, 3, padding=1)

    def forward_features(
        self,
        fused: torch.Tensor,
        target_f2: torch.Tensor,
        target_f1: torch.Tensor,
    ) -> torch.Tensor:
        d2 = self.up2(fused) + target_f2
        d1 = self.up1(d2) + target_f1
        return d1

    def forward(
        self,
        fused: torch.Tensor,
        target_f2: torch.Tensor,
        target_f1: torch.Tensor,
        noisy: torch.Tensor,
    ) -> torch.Tensor:
        d1 = self.forward_features(fused, target_f2, target_f1)
        return torch.clamp(noisy + self.head(d1), 0.0, 1.0)


class SingleFrameBaseline(nn.Module):
    """B0: current received frame only."""

    def __init__(self, base: int = 32):
        super().__init__()
        self.encoder = PyramidEncoder(1, base)
        self.decoder = PyramidDecoder(base)

    def forward(
        self,
        noisy: torch.Tensor,
        prev_key: torch.Tensor | None = None,
        next_key: torch.Tensor | None = None,
        meta: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        f1, f2, f3 = self.encoder(noisy)
        return {"restored": self.decoder(f3, f2, f1, noisy)}


class ConcatBaseline(nn.Module):
    """B1: concatenate current and two keyframes at the image input."""

    def __init__(self, base: int = 32):
        super().__init__()
        self.encoder = PyramidEncoder(3, base)
        self.decoder = PyramidDecoder(base)

    def forward(
        self,
        noisy: torch.Tensor,
        prev_key: torch.Tensor,
        next_key: torch.Tensor,
        meta: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        f1, f2, f3 = self.encoder(torch.cat([noisy, prev_key, next_key], dim=1))
        return {"restored": self.decoder(f3, f2, f1, noisy)}


class ResidualFeatureAlign(nn.Module):
    """A lightweight residual alignment proxy for the first local baseline."""

    def __init__(self, channels: int):
        super().__init__()
        self.delta = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, target: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        return key + self.delta(torch.cat([target, key], dim=1))


class FlowFeatureAlign(nn.Module):
    """Predict a small dense offset and warp Key features into target space."""

    def __init__(self, channels: int, max_flow: float = 8.0):
        super().__init__()
        self.max_flow = max_flow
        self.flow_head = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, 2, 3, padding=1),
        )
        # Start close to identity so the new path is a stable extension of
        # the existing feature-memory baseline.
        nn.init.zeros_(self.flow_head[-1].weight)
        nn.init.zeros_(self.flow_head[-1].bias)

    def forward(self, target: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        flow = torch.tanh(self.flow_head(torch.cat([target, key], dim=1))) * self.max_flow
        height, width = target.shape[-2:]
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height, device=target.device, dtype=target.dtype),
            torch.linspace(-1.0, 1.0, width, device=target.device, dtype=target.dtype),
            indexing="ij",
        )
        base_grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).expand(target.shape[0], -1, -1, -1)
        flow_x = flow[:, 0] * (2.0 / max(width - 1, 1))
        flow_y = flow[:, 1] * (2.0 / max(height - 1, 1))
        sampling_grid = base_grid + torch.stack([flow_x, flow_y], dim=-1)
        return F.grid_sample(
            key,
            sampling_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )


class KeyframeMemoryBaseline(nn.Module):
    """B2/B3/B4: shared key encoder and explicit bidirectional memory.

    Flags make the planned ablations executable without duplicating models:
    - use_metadata_gate=False gives B2;
    - use_metadata_gate=True gives B3;
    - use_alignment=True adds the residual alignment used in B4.
    """

    def __init__(
        self,
        base: int = 32,
        meta_dim: int = 10,
        use_metadata_gate: bool = True,
        use_alignment: bool = False,
        use_flow_alignment: bool = False,
        with_heads: bool = True,
    ):
        super().__init__()
        self.meta_dim = meta_dim
        self.use_metadata_gate = use_metadata_gate
        self.use_alignment = use_alignment
        self.use_flow_alignment = use_flow_alignment
        self.with_heads = with_heads
        self.target_encoder = PyramidEncoder(1, base)
        self.key_encoder = PyramidEncoder(1, base)
        c1, c2, c3 = base, base * 2, base * 4
        self.memory = nn.Sequential(
            nn.Conv2d(c3 * 2, c3, 1),
            nn.GELU(),
            ResidualBlock(c3),
        )
        self.decoder = PyramidDecoder(base)
        align = FlowFeatureAlign if use_flow_alignment else ResidualFeatureAlign
        self.prev_align2 = align(c2)
        self.next_align2 = align(c2)
        self.prev_align3 = align(c3)
        self.next_align3 = align(c3)
        self.meta_gate = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.GELU(),
            nn.Linear(64, 2 + c3),
        )
        if with_heads:
            self.confidence_head = nn.Conv2d(c1, 2, 3, padding=1)
            self.uncertainty_head = nn.Conv2d(c1, 1, 3, padding=1)

    def forward(
        self,
        noisy: torch.Tensor,
        prev_key: torch.Tensor,
        next_key: torch.Tensor,
        meta: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        t1, t2, t3 = self.target_encoder(noisy)
        p1, p2, p3 = self.key_encoder(prev_key)
        n1, n2, n3 = self.key_encoder(next_key)

        if self.use_alignment:
            p2 = self.prev_align2(t2, p2)
            n2 = self.next_align2(t2, n2)
            p3 = self.prev_align3(t3, p3)
            n3 = self.next_align3(t3, n3)

        similarity = torch.cat(
            [(t3 * p3).mean(dim=1, keepdim=True), (t3 * n3).mean(dim=1, keepdim=True)],
            dim=1,
        )
        if self.use_metadata_gate:
            gate = self.meta_gate(meta)
            direction_bias = gate[:, :2].unsqueeze(-1).unsqueeze(-1)
            channel_gate = torch.sigmoid(gate[:, 2:].unsqueeze(-1).unsqueeze(-1))
            similarity = similarity + direction_bias
        else:
            channel_gate = torch.ones(
                t3.shape[0], t3.shape[1], 1, 1, device=t3.device, dtype=t3.dtype
            )
        weights = torch.softmax(similarity, dim=1)
        key_memory = weights[:, 0:1] * p3 + weights[:, 1:2] * n3
        key_memory = key_memory * channel_gate
        fused = self.memory(torch.cat([t3, t3 + key_memory], dim=1))
        d1 = self.decoder.forward_features(fused, t2, t1)
        restored = torch.clamp(noisy + self.decoder.head(d1), 0.0, 1.0)

        output: dict[str, torch.Tensor] = {
            "restored": restored,
            "key_weights": weights,
        }
        if self.with_heads:
            output["confidence"] = self.confidence_head(d1)
            output["uncertainty"] = F.softplus(self.uncertainty_head(d1))
        return output


def build_model(name: str, base: int = 32) -> nn.Module:
    name = name.lower()
    if name == "nafnet":
        return NAFNetBaseline(width=base)
    if name == "b0":
        return SingleFrameBaseline(base=base)
    if name == "b1":
        return ConcatBaseline(base=base)
    if name == "b2":
        return KeyframeMemoryBaseline(base=base, use_metadata_gate=False, use_alignment=False, with_heads=False)
    if name in {"b3", "kfm"}:
        return KeyframeMemoryBaseline(base=base, use_metadata_gate=True, use_alignment=False, with_heads=True)
    if name in {"b4", "ref", "b5"}:
        return KeyframeMemoryBaseline(base=base, use_metadata_gate=True, use_alignment=True, with_heads=True)
    if name in {"warp", "refwarp", "b6"}:
        return KeyframeMemoryBaseline(
            base=base,
            use_metadata_gate=True,
            use_alignment=True,
            use_flow_alignment=True,
            with_heads=True,
        )
    raise ValueError(
        f"Unknown model {name!r}; choose nafnet, b0, b1, b2, b3 (kfm), "
        "b4 (ref/b5), or warp (refwarp/b6)"
    )
