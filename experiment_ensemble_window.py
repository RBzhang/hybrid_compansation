r"""Ensemble the multi-frame window model with a single-frame denoiser.

Two architectures make different mistakes; averaging their outputs is a cheap
test of how much of the remaining error is architecture-specific.

    & $py .\experiment_ensemble_window.py --condition=wireless `
        --cache data/array_cache_severe --restored-cache data/array_cache_restored_wireless `
        --window-checkpoint runs/window_wireless_v2_20k/best.pt `
        --single-checkpoint runs/nafnet_wireless_v1/best.pt --single-model nafnet `
        --out runs/window_wireless_v2_20k/ensemble_window_nafnet.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from losses import ms_ssim_std_per_sample, ssim_per_sample
from window_data import WindowDataset, shared_window_crop, window_collate
from window_models_v2 import build_window_model_v2
from models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/metaiot_received_dataset")
    parser.add_argument("--condition", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--restored-cache", required=True)
    parser.add_argument("--window-checkpoint", required=True)
    parser.add_argument("--single-checkpoint", required=True)
    parser.add_argument("--single-model", default="nafnet")
    parser.add_argument("--neighbors", default="-2,-1,1,2")
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def stats(psnr: np.ndarray, ssim: np.ndarray, ms: np.ndarray) -> dict[str, float]:
    return {
        "psnr_mean": float(psnr.mean()),
        "ssim_mean": float(ssim.mean()),
        "ms_ssim_std_mean": float(ms.mean()),
        "tier_c_pass_rate": float(((psnr >= 25) & (ssim >= 0.90)).mean()),
        "tier_b_pass_rate": float(((psnr >= 30) & (ssim >= 0.95)).mean()),
    }


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    offsets = [int(part) for part in args.neighbors.split(",") if part.strip()]
    dataset = WindowDataset(
        data_root=args.data_root,
        split=args.split,
        condition=args.condition,
        cache=args.cache,
        neighbor_offsets=offsets,
        use_clean_keys=True,
        crop_size=0,
        train=False,
        neighbor_source="restored",
        restored_cache=args.restored_cache,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
                        pin_memory=True, collate_fn=window_collate)
    window = build_window_model_v2(num_neighbors=len(offsets), num_keys=2).to(device)
    window.load_state_dict(torch.load(args.window_checkpoint, map_location=device, weights_only=False)["model"])
    window.eval()
    single = build_model(args.single_model).to(device)
    single.load_state_dict(torch.load(args.single_checkpoint, map_location=device, weights_only=False)["model"])
    single.eval()

    buckets: dict[str, dict[str, list[float]]] = {
        name: {"psnr": [], "ssim": [], "ms": []} for name in ("window", "single", "ensemble")
    }

    def record(name: str, restored: torch.Tensor, clean: torch.Tensor) -> None:
        mse = (restored - clean).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
        buckets[name]["psnr"].extend((10.0 * torch.log10(1.0 / mse)).cpu().tolist())
        buckets[name]["ssim"].extend(ssim_per_sample(restored, clean).cpu().tolist())
        buckets[name]["ms"].extend(ms_ssim_std_per_sample(restored, clean).cpu().tolist())

    with torch.no_grad():
        for batch in loader:
            batch = shared_window_crop(batch, 0, train=False)
            noisy = batch["noisy"].to(device).float().div_(255.0)
            clean = batch["clean"].to(device).float().div_(255.0)
            neighbors = batch["neighbors"].to(device).float().div_(255.0)
            keys = batch["keys"].to(device).float().div_(255.0) if batch["keys"] is not None else None
            meta = batch["meta"].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                out_window = window(noisy, neighbors, keys, meta)["restored"].float().clamp(0, 1)
                out_single = single(noisy, noisy, noisy, meta)["restored"].float().clamp(0, 1)
            record("window", out_window, clean)
            record("single", out_single, clean)
            record("ensemble", 0.5 * (out_window + out_single), clean)

    report = {"condition": args.condition, "variants": {}}
    for name, values in buckets.items():
        psnr = np.asarray(values["psnr"])
        report["variants"][name] = stats(psnr, np.asarray(values["ssim"]), np.asarray(values["ms"]))
        print(f"{name:<10} PSNR={report['variants'][name]['psnr_mean']:.3f} "
              f"SSIM={report['variants'][name]['ssim_mean']:.4f} "
              f"tierC={report['variants'][name]['tier_c_pass_rate']:.1%}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
