"""Small coarse-to-fine flow network for reference alignment.

Motivation (see ``docs/WINDOW_V3_PREALIGNED_2026-11-28.md``): the reference
branch is limited by motion. Farneback flow estimated from the *restored* target
raises the warped-reference PSNR from 20.0 dB (unaligned) to 26.5 dB, and that
alone moved wireless from 28.92 to 29.56 dB before retraining. A learned flow
with clean photometric supervision should do better and is cheap to run.

The network predicts flow at 1/4 resolution, refines it at 1/2, and the caller
upsamples to full resolution. Inputs are the single-frame restored target and the
single-frame restored reference, i.e. exactly the tensors available at test time.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from models import ResidualBlock


def _conv(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1)


class FlowNet(nn.Module):
    def __init__(self, base: int = 24):
        super().__init__()
        self.stem = nn.Sequential(_conv(2, base), nn.GELU(), ResidualBlock(base))
        self.down2 = nn.Sequential(_conv(base, base * 2, stride=2), nn.GELU(), ResidualBlock(base * 2))
        self.down4 = nn.Sequential(
            _conv(base * 2, base * 4, stride=2),
            nn.GELU(),
            ResidualBlock(base * 4),
            ResidualBlock(base * 4),
        )
        self.flow4 = nn.Conv2d(base * 4, 2, 3, padding=1)
        self.refine2 = nn.Sequential(
            _conv(base * 4 + base * 2 + 2, base * 2),
            nn.GELU(),
            ResidualBlock(base * 2),
            nn.Conv2d(base * 2, 2, 3, padding=1),
        )
        # start from a zero residual: Farneback-level alignment is the baseline
        nn.init.zeros_(self.flow4.weight)
        nn.init.zeros_(self.flow4.bias)
        nn.init.zeros_(self.refine2[-1].weight)
        nn.init.zeros_(self.refine2[-1].bias)

    def forward(self, target: torch.Tensor, reference: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return flow at 1/2 resolution in full-resolution pixel units."""
        features = self.stem(torch.cat([target, reference], dim=1))
        f2 = self.down2(features)
        f4 = self.down4(f2)
        flow4 = self.flow4(f4)
        up4 = F.interpolate(flow4, size=f2.shape[-2:], mode="bilinear", align_corners=False) * 2.0
        refinement = self.refine2(torch.cat([f2, F.interpolate(f4, size=f2.shape[-2:], mode="bilinear", align_corners=False), up4], dim=1))
        flow2 = up4 + refinement
        return {"flow2": flow2, "flow4": flow4}


def warp_with_flow(image: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Warp ``image`` with a flow field given in full-resolution pixel units.

    ``image`` and ``flow`` must share the same spatial size.
    """
    height, width = image.shape[-2:]
    grid_y, grid_x = torch.meshgrid(
        torch.arange(height, device=image.device, dtype=image.dtype),
        torch.arange(width, device=image.device, dtype=image.dtype),
        indexing="ij",
    )
    sample_x = grid_x + flow[:, 0]
    sample_y = grid_y + flow[:, 1]
    normalised_x = 2.0 * sample_x / max(width - 1, 1) - 1.0
    normalised_y = 2.0 * sample_y / max(height - 1, 1) - 1.0
    grid = torch.stack([normalised_x, normalised_y], dim=-1)
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=True)


def warp_at_half_resolution(image_half: torch.Tensor, flow2: torch.Tensor) -> torch.Tensor:
    return warp_with_flow(image_half, flow2)


def upsample_flow(flow2: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Upsample 1/2-resolution flow (pixel units) to ``size`` (full resolution)."""
    flow = F.interpolate(flow2, size=size, mode="bilinear", align_corners=False)
    return flow * 2.0
