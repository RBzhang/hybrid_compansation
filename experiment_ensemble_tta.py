r"""Cheap gains from checkpoint ensembling and horizontal-flip test-time augmentation.

Uses only existing checkpoints (no training). Reports per-frame metrics for:

* each seed alone,
* the mean of the two seeds,
* horizontal-flip TTA of a single checkpoint,
* the mean of the two seeds with TTA.

Example
-------
    & $py .\experiment_ensemble_tta.py `
        --data-root data/metaiot_received_dataset --condition=-70dB `
        --cache data/array_cache_severe `
        --checkpoints runs/warp_neg70_cleankey_v2_20k/best.pt runs/seed_variance_2026_11_25/warp_gop10_neg70dB_seed2024_v2_20k/best.pt `
        --out runs/fidelity_2026_11_25/ensemble_tta_neg70.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import MetaIoTFrameDataset, add_batch_key_diffs, collate_records
from losses import ms_ssim_std_per_sample, ssim_per_sample
from models import build_model

KEY_DIFF_MODELS = {"b3", "b4", "ref", "b5", "warp", "refwarp", "b6"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--model", default="warp")
    parser.add_argument("--metadata-dir", default=None)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--crop-size", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def load_model(path: str, model_name: str, base: int, device: torch.device):
    model = build_model(model_name, base=base).to(device)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def forward(model, noisy, prev_key, next_key, meta, device, flip: bool = False):
    if flip:
        noisy, prev_key, next_key = (torch.flip(t, dims=[3]) for t in (noisy, prev_key, next_key))
    diff_batch = {"noisy": noisy, "prev_key": prev_key, "next_key": next_key, "meta": meta}
    add_batch_key_diffs(diff_batch)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        output = model(noisy, prev_key, next_key, diff_batch["meta"])
    restored = output["restored"].float().clamp(0.0, 1.0)
    if flip:
        restored = torch.flip(restored, dims=[3])
    return restored


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = MetaIoTFrameDataset(
        args.data_root,
        split=args.split,
        crop_size=args.crop_size,
        train=False,
        conditions=[args.condition],
        compute_key_diffs=False,
        load_keys=True,
        cache_size=1024,
        array_cache_root=args.cache,
        key_source="clean",
        non_key_only=True,
        metadata_dir=args.metadata_dir,
        preload_arrays=True,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
                        pin_memory=True, collate_fn=collate_records)
    models = [load_model(path, args.model, args.base, device) for path in args.checkpoints]

    accumulators: dict[str, dict[str, list[float]]] = {}
    for name in ("single_0", "single_1", "ensemble", "tta_single_0", "ensemble_tta"):
        accumulators[name] = {"psnr": [], "ssim": [], "ms": []}

    def record(name: str, restored: torch.Tensor, clean: torch.Tensor) -> None:
        mse = (restored - clean).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
        accumulators[name]["psnr"].extend((10.0 * torch.log10(1.0 / mse)).cpu().tolist())
        accumulators[name]["ssim"].extend(ssim_per_sample(restored, clean).cpu().tolist())
        accumulators[name]["ms"].extend(ms_ssim_std_per_sample(restored, clean).cpu().tolist())

    with torch.no_grad():
        for batch in loader:
            noisy = batch["noisy"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)
            prev_key = batch["prev_key"].to(device, non_blocking=True)
            next_key = batch["next_key"].to(device, non_blocking=True)
            meta = batch["meta"].to(device, non_blocking=True)
            outputs = [forward(m, noisy, prev_key, next_key, meta, device) for m in models]
            flips = [forward(m, noisy, prev_key, next_key, meta, device, flip=True) for m in models]
            record("single_0", outputs[0], clean)
            record("tta_single_0", 0.5 * (outputs[0] + flips[0]), clean)
            if len(models) > 1:
                record("single_1", outputs[1], clean)
                record("ensemble", 0.5 * (outputs[0] + outputs[1]), clean)
                tta_0 = 0.5 * (outputs[0] + flips[0])
                tta_1 = 0.5 * (outputs[1] + flips[1])
                record("ensemble_tta", 0.5 * (tta_0 + tta_1), clean)

    report = {
        "protocol": {
            "condition": args.condition,
            "checkpoints": args.checkpoints,
            "crop_size": args.crop_size,
            "note": "no training; ensembling/TTA only",
        },
        "variants": [],
    }
    for name, values in accumulators.items():
        if not values["psnr"]:
            continue
        psnr = np.asarray(values["psnr"])
        ssim = np.asarray(values["ssim"])
        report["variants"].append(
            {
                "variant": name,
                "count": int(psnr.size),
                "psnr_mean": float(psnr.mean()),
                "ssim_mean": float(ssim.mean()),
                "ms_ssim_std_mean": float(np.mean(values["ms"])),
                "tier_c_pass_rate": float(((psnr >= 25) & (ssim >= 0.90)).mean()),
            }
        )
        print(f"{name:<14} PSNR={psnr.mean():.3f} SSIM={ssim.mean():.4f} tierC={((psnr >= 25) & (ssim >= 0.90)).mean():.1%}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
