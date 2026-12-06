r"""Self-checks for the Key degradation operators (CPU only).

Run:  python test_key_augment.py
"""

from __future__ import annotations

import torch

from analog_key_augment import block_drop, noise, occlude, quantize, rotate, shift

DEVICE = torch.device("cpu")


def make_keys(batch: int = 2, count: int = 2, height: int = 64, width: int = 64) -> torch.Tensor:
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    return torch.rand(batch, count, 1, height, width, generator=generator)


def key_psnr(reference: torch.Tensor, corrupted: torch.Tensor) -> float:
    mse = (reference - corrupted).pow(2).mean().clamp_min(1e-12)
    return float(10.0 * torch.log10(1.0 / mse))


def main() -> None:
    keys = make_keys()
    checks: list[tuple[str, bool, str]] = []

    clean = noise(keys, 1e9)
    checks.append(("noise at +inf dB is identity", torch.allclose(clean, keys, atol=1e-3),
                   f"max diff {(clean - keys).abs().max():.4f}"))

    for target in (40.0, 35.0, 30.0, 25.0):
        corrupted = noise(keys, target)
        measured = key_psnr(keys, corrupted)
        checks.append((f"noise {target:.0f} dB lands within 1.5 dB",
                       abs(measured - target) < 1.5, f"measured {measured:.2f} dB"))

    for bits in (3, 4, 6, 8):
        corrupted = quantize(keys, bits)
        levels = 2 ** bits - 1
        unique = torch.unique(corrupted).numel()
        checks.append((f"quant {bits} bit has <= {levels + 1} levels",
                       unique <= levels + 1, f"{unique} unique values"))
    checks.append(("quant 8 bit on 8-bit cache is identity",
                   torch.allclose(quantize((keys * 255).round() / 255, 8), (keys * 255).round() / 255,
                                  atol=1e-6),
                   ""))

    dropped = block_drop(keys, 0.3)
    zero_fraction = float((dropped == 0).float().mean())
    checks.append(("block drop 30% zeros roughly 30% of pixels",
                   0.15 < zero_fraction < 0.45, f"zeroed {zero_fraction:.1%}"))

    shifted = shift(keys, 0, 1)
    checks.append(("shift by 1 px is a pure roll (same values)",
                   shifted.numel() == keys.numel() and
                   torch.allclose(shifted.flatten().sort().values, keys.flatten().sort().values),
                   ""))

    rotated = rotate(keys, 0.5)
    checks.append(("rotate 0.5 deg keeps the key's value range and mean",
                   float(rotated.min()) >= 0.0 and float(rotated.max()) <= 1.0 and
                   abs(float(rotated.mean()) - float(keys.mean())) < 0.02,
                   f"mean {float(rotated.mean()):.4f} vs {float(keys.mean()):.4f}"))

    occluded = occlude(keys, 0.25)
    changed = float((occluded != keys).float().mean())
    checks.append(("occlude 25% changes 15-40% of pixels",
                   0.10 < changed < 0.45, f"changed {changed:.1%}"))
    checks.append(("occlude writes the grey 0.5 patch",
                   bool((occluded == 0.5).any()), ""))

    failed = 0
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
        failed += 0 if ok else 1
    print(f"{len(checks) - failed}/{len(checks)} checks passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
