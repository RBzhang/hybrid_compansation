r"""Test-time Key degradations shared by training augmentation and the sweep.

The GOP Keys are ideal ground-truth frames.  A real hybrid link delivers them
through a digital side channel: they can arrive noisy, coarsely quantised, with
lost blocks, geometrically misaligned, rotated or partially occluded.  The sweep in
``evaluate_analog_key_robustness.py`` measures how much each of those costs the
restoration model; the training augmentation reuses the exact same operators so
that "trained with degradation X" and "evaluated under degradation X" mean the same
thing.

All functions take ``keys`` of shape ``[B, K, 1, H, W]`` in ``[0, 1]`` and return
a tensor of the same shape.
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def noise(keys: torch.Tensor, psnr: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """Additive Gaussian noise at the requested Key PSNR (dB)."""
    sigma = 10.0 ** (-float(psnr) / 20.0)
    sample = torch.randn(keys.shape, device=keys.device, dtype=keys.dtype, generator=generator)
    return (keys + sample * sigma).clamp(0.0, 1.0)


def quantize(keys: torch.Tensor, bits: int) -> torch.Tensor:
    """Uniform quantisation to ``bits`` per pixel."""
    levels = float(2 ** int(bits) - 1)
    return (torch.round(keys * levels) / levels).clamp(0.0, 1.0)


def block_drop(keys: torch.Tensor, fraction: float, block: int = 8,
               generator: torch.Generator | None = None) -> torch.Tensor:
    """Zero out ``fraction`` of 8x8 blocks (a packet-loss proxy)."""
    batch, count, _, height, width = keys.shape
    mask = torch.rand(
        batch, count, 1, height // block, width // block,
        device=keys.device, dtype=keys.dtype, generator=generator,
    )
    keep = (mask >= fraction).to(keys.dtype)
    keep = F.interpolate(
        keep.reshape(-1, 1, height // block, width // block),
        size=(height, width), mode="nearest",
    ).reshape(batch, count, 1, height, width)
    return keys * keep


def shift(keys: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Integer-pixel translation of the Key (misalignment proxy)."""
    return torch.roll(keys, shifts=(int(dy), int(dx)), dims=(-2, -1))


def rotate(keys: torch.Tensor, degrees: float) -> torch.Tensor:
    """Small rotation about the frame centre."""
    angle = math.radians(float(degrees))
    cos, sin = math.cos(angle), math.sin(angle)
    theta = torch.tensor(
        [[cos, -sin, 0.0], [sin, cos, 0.0]], device=keys.device, dtype=keys.dtype
    ).unsqueeze(0).expand(keys.shape[0] * keys.shape[1], -1, -1)
    flat = keys.reshape(-1, 1, keys.shape[-2], keys.shape[-1])
    grid = F.affine_grid(theta, flat.shape, align_corners=False)
    warped = F.grid_sample(flat, grid, align_corners=False, padding_mode="border")
    return warped.reshape_as(keys)


def occlude(keys: torch.Tensor, fraction: float,
            generator: torch.Generator | None = None) -> torch.Tensor:
    """Paste one grey square covering ``fraction`` of each Key's area."""
    keys = keys.clone()
    batch, count, _, height, width = keys.shape
    side_h = max(1, int(round(height * math.sqrt(float(fraction)))))
    side_w = max(1, int(round(width * math.sqrt(float(fraction)))))
    for b in range(batch):
        for k in range(count):
            top = torch.randint(0, height - side_h + 1, (1,), device=keys.device,
                                generator=generator).item()
            left = torch.randint(0, width - side_w + 1, (1,), device=keys.device,
                                 generator=generator).item()
            keys[b, k, :, top:top + side_h, left:left + side_w] = 0.5
    return keys
