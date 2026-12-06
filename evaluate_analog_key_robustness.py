r"""Key-degradation sweep: how robust is the burst model to imperfect Keys?

The Keys are the clean GOP frames.  In a real hybrid link they arrive through a
digital side channel and can be noisy, quantised, corrupted by block loss,
misaligned, delayed or partially occluded.  This script corrupts the *test-time*
Key tensor only (no retraining) and reports PSNR/SSIM versus the resulting Key
quality, which is what a paper needs to claim robustness.

    conda run -n kun python evaluate_analog_key_robustness.py `
        --checkpoint runs\analog_burstk6_base64_48k_ssim_v1\best_ema.pt `
        --base 64 --gop 10 --neighbors=-3,-2,-1,1,2,3 `
        --max-frames-per-rate 400 --out runs\key_robustness_gop10.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from analog_data import AnalogWindowDataset, analog_collate
from analog_models import build_analog_model
from losses import ssim_per_sample

RATES = (100, 200, 300, 400, 500)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--arch", default="burstk")
    parser.add_argument("--base", type=int, default=64)
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--restored-root", default="data/analog_restored")
    parser.add_argument("--warped-root", default="data/analog_warped")
    parser.add_argument("--gop", type=int, default=10)
    parser.add_argument("--neighbors", default="-3,-2,-1,1,2,3")
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--max-frames-per-rate", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def apply_condition(keys: torch.Tensor, prior: torch.Tensor, spec: dict) -> torch.Tensor:
    """Corrupt the Key tensor [B, K, 1, H, W] in [0, 1]."""
    kind = spec["kind"]
    if kind == "clean":
        return keys
    if kind == "prior":
        return prior.unsqueeze(1).expand(-1, keys.shape[1], -1, -1, -1).contiguous()
    if kind == "noise":
        sigma = 10.0 ** (-spec["psnr"] / 20.0)
        return (keys + torch.randn_like(keys) * sigma).clamp(0.0, 1.0)
    if kind == "quant":
        levels = float(2 ** spec["bits"] - 1)
        return (torch.round(keys * levels) / levels).clamp(0.0, 1.0)
    if kind == "drop":
        block = 8
        batch, count, _, height, width = keys.shape
        mask = torch.rand(batch, count, 1, height // block, width // block, device=keys.device)
        keep = (mask >= spec["fraction"]).float()
        keep = torch.nn.functional.interpolate(
            keep.reshape(-1, 1, height // block, width // block),
            size=(height, width), mode="nearest",
        ).reshape(batch, count, 1, height, width)
        return keys * keep
    if kind == "shift":
        return torch.roll(keys, shifts=(spec["dy"], spec["dx"]), dims=(-2, -1))
    if kind == "rot":
        angle = math.radians(spec["deg"])
        cos, sin = math.cos(angle), math.sin(angle)
        theta = torch.tensor([[cos, -sin, 0.0], [sin, cos, 0.0]], device=keys.device, dtype=keys.dtype)
        theta = theta.unsqueeze(0).expand(keys.shape[0] * keys.shape[1], -1, -1)
        flat = keys.reshape(-1, 1, keys.shape[-2], keys.shape[-1])
        grid = torch.nn.functional.affine_grid(theta, flat.shape, align_corners=False)
        warped = torch.nn.functional.grid_sample(flat, grid, align_corners=False, padding_mode="border")
        return warped.reshape_as(keys)
    if kind == "occlude":
        keys = keys.clone()
        batch, count, _, height, width = keys.shape
        area = spec["fraction"]
        side_h = max(1, int(round(height * math.sqrt(area))))
        side_w = max(1, int(round(width * math.sqrt(area))))
        for b in range(batch):
            for k in range(count):
                top = torch.randint(0, height - side_h + 1, (1,), device=keys.device).item()
                left = torch.randint(0, width - side_w + 1, (1,), device=keys.device).item()
                keys[b, k, :, top:top + side_h, left:left + side_w] = 0.5
        return keys
    raise ValueError(kind)


def conditions() -> list[tuple[str, dict]]:
    specs: list[tuple[str, dict]] = [("clean", {"kind": "clean"})]
    for psnr in (40, 35, 30, 25, 20):
        specs.append((f"noise{psnr}", {"kind": "noise", "psnr": psnr}))
    for bits in (8, 6, 4, 3):
        specs.append((f"quant{bits}b", {"kind": "quant", "bits": bits}))
    for fraction in (0.05, 0.10, 0.20, 0.30):
        specs.append((f"drop{int(fraction*100)}pct", {"kind": "drop", "fraction": fraction}))
    for shift in (1, 2):
        specs.append((f"shift{shift}px", {"kind": "shift", "dx": shift, "dy": 0}))
    for deg in (0.5, 1.0):
        specs.append((f"rot{deg}deg", {"kind": "rot", "deg": deg}))
    for fraction in (0.10, 0.25, 0.40):
        specs.append((f"occ{int(fraction*100)}pct", {"kind": "occlude", "fraction": fraction}))
    specs.append(("key=prior", {"kind": "prior"}))
    return specs


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rates = [int(part) for part in args.rates.split(",") if part.strip()]
    offsets = tuple(int(part) for part in args.neighbors.split(",") if part.strip())
    model = build_analog_model(
        args.arch, base=args.base, num_neighbors=len(offsets), num_keys=2
    ).to(device)
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])
    model.eval()

    result = {"checkpoint": args.checkpoint, "gop": args.gop,
              "max_frames_per_rate": args.max_frames_per_rate, "conditions": {}}
    for name, spec in conditions():
        per_rate_psnr: dict[str, list[float]] = {}
        per_rate_ssim: dict[str, list[float]] = {}
        per_rate_key_psnr: dict[str, list[float]] = {}
        with torch.no_grad():
            for rate in rates:
                dataset = AnalogWindowDataset(
                    split="test", rates=[rate], gop=args.gop, crop_size=0, train=False,
                    cache_root=args.cache_root, restored_root=args.restored_root,
                    warped_root=args.warped_root, use_clean_keys=True,
                    neighbor_offsets=offsets, prealigned=True, preload=False,
                )
                loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                                    num_workers=0, collate_fn=analog_collate)
                seen = 0
                for batch in loader:
                    if seen >= args.max_frames_per_rate:
                        break
                    noisy = batch["noisy"].to(device).float().div_(255.0)
                    clean = batch["clean"].to(device).float().div_(255.0)
                    prior = batch["prior"].to(device).float().div_(255.0)
                    neighbors = batch["neighbors"].to(device).float().div_(255.0)
                    keys = batch["keys"].to(device).float().div_(255.0)
                    meta = batch["meta"].to(device)
                    corrupted = apply_condition(keys, prior, spec)
                    key_mse = (corrupted - keys).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
                    key_psnr = 10.0 * torch.log10(1.0 / key_mse)
                    with torch.autocast(device_type=device.type, dtype=torch.float16,
                                        enabled=device.type == "cuda"):
                        output = model(noisy, neighbors, corrupted, meta, prior=prior)
                    restored = output["restored"].float().clamp(0.0, 1.0)
                    mse = (restored - clean).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
                    psnr = 10.0 * torch.log10(1.0 / mse)
                    ssim = ssim_per_sample(restored, clean)
                    per_rate_psnr.setdefault(str(rate), []).extend(psnr.cpu().tolist())
                    per_rate_ssim.setdefault(str(rate), []).extend(ssim.cpu().tolist())
                    per_rate_key_psnr.setdefault(str(rate), []).extend(key_psnr.cpu().tolist())
                    seen += restored.shape[0]
        entry = {}
        for rate in rates:
            values = np.asarray(per_rate_psnr[str(rate)])
            entry[str(rate)] = {
                "psnr": float(values.mean()),
                "ssim": float(np.mean(per_rate_ssim[str(rate)])),
                "key_psnr": float(np.mean(per_rate_key_psnr[str(rate)])),
                "frames": int(values.size),
            }
        result["conditions"][name] = entry
        overall = float(np.mean([entry[str(rate)]["psnr"] for rate in rates]))
        print(f"{name:>14}: mean PSNR {overall:.3f} | key PSNR {entry[str(rates[0])]['key_psnr']:.3f}",
              flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
