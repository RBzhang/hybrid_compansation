from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import CONDITION_ORDER, MetaIoTFrameDataset, add_batch_key_diffs, collate_records
from losses import ms_ssim_per_sample, ssim_per_sample
from models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", default="warp", choices=("warp", "refwarp", "b6"))
    parser.add_argument("--condition", required=True)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--array-cache-root", default=None)
    parser.add_argument("--rates", nargs="+", type=float, default=[0.001, 0.005, 0.01, 0.02])
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def metrics(restored: torch.Tensor, clean: torch.Tensor) -> dict[str, torch.Tensor]:
    error = restored - clean
    mse = error.pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
    return {
        "psnr_db": 10.0 * torch.log10(1.0 / mse),
        "mae": error.abs().flatten(1).mean(dim=1),
        "ssim": ssim_per_sample(restored, clean),
        "ms_ssim": ms_ssim_per_sample(restored, clean),
    }


def corrupt_pixels(
    key: torch.Tensor,
    rate: float,
    generator: torch.Generator,
) -> torch.Tensor:
    if rate <= 0:
        return key
    if rate >= 1:
        raise ValueError("pixel corruption rate must be smaller than 1")
    mask = torch.rand(
        key.shape,
        generator=generator,
        device=key.device,
        dtype=torch.float32,
    ) < rate
    replacement = torch.rand(
        key.shape,
        generator=generator,
        device=key.device,
        dtype=key.dtype,
    )
    return torch.where(mask, replacement, key)


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    dataset = MetaIoTFrameDataset(
        args.data_root,
        split=args.split,
        crop_size=args.crop_size,
        train=False,
        conditions=[args.condition],
        compute_key_diffs=False,
        load_keys=True,
        cache_size=1024,
        array_cache_root=args.array_cache_root,
        key_source="clean",
        non_key_only=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_records,
    )
    model = build_model(args.model, base=args.base).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    rates = [0.0] + sorted(set(float(rate) for rate in args.rates))
    totals: dict[str, dict[str, list[float]]] = OrderedDict()
    for rate in rates:
        totals[f"{rate:.6f}"] = {
            "psnr_db": [],
            "ssim": [],
            "ms_ssim": [],
            "mae": [],
        }
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    with torch.no_grad():
        for batch in loader:
            noisy = batch["noisy"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)
            prev_key = batch["prev_key"].to(device, non_blocking=True)
            next_key = batch["next_key"].to(device, non_blocking=True)
            base_meta = batch["meta"].to(device, non_blocking=True)
            for rate in rates:
                if rate == 0:
                    corrupted_prev = prev_key
                    corrupted_next = next_key
                else:
                    corrupted_prev = corrupt_pixels(prev_key, rate, generator)
                    corrupted_next = corrupt_pixels(next_key, rate, generator)
                diff_batch = {
                    "noisy": noisy,
                    "prev_key": corrupted_prev,
                    "next_key": corrupted_next,
                    "meta": base_meta.clone(),
                }
                add_batch_key_diffs(diff_batch)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16 if device.type == "cuda" else torch.float32,
                    enabled=device.type == "cuda",
                ):
                    output = model(
                        noisy,
                        corrupted_prev,
                        corrupted_next,
                        diff_batch["meta"],
                    )
                batch_metrics = metrics(output["restored"], clean)
                bucket = totals[f"{rate:.6f}"]
                for name, values in batch_metrics.items():
                    bucket[name].extend(float(value.cpu()) for value in values)
    result_rates = OrderedDict()
    clean_reference = None
    for rate in rates:
        key = f"{rate:.6f}"
        values = totals[key]
        summary = {
            "pixel_error_rate": rate,
            "count": len(values["psnr_db"]),
            "psnr_db": sum(values["psnr_db"]) / len(values["psnr_db"]),
            "ssim": sum(values["ssim"]) / len(values["ssim"]),
            "ms_ssim": sum(values["ms_ssim"]) / len(values["ms_ssim"]),
            "mae": sum(values["mae"]) / len(values["mae"]),
        }
        if rate == 0:
            clean_reference = summary
            summary["delta_vs_clean_key"] = {
                "psnr_db": 0.0,
                "ssim": 0.0,
                "ms_ssim": 0.0,
                "mae": 0.0,
            }
        else:
            assert clean_reference is not None
            summary["delta_vs_clean_key"] = {
                "psnr_db": summary["psnr_db"] - clean_reference["psnr_db"],
                "ssim": summary["ssim"] - clean_reference["ssim"],
                "ms_ssim": summary["ms_ssim"] - clean_reference["ms_ssim"],
                "mae": summary["mae"] - clean_reference["mae"],
            }
        result_rates[key] = summary
    result = {
        "condition": args.condition,
        "split": args.split,
        "model": args.model,
        "checkpoint": str(args.checkpoint),
        "count": len(dataset),
        "protocol": "clean Key frames with sparse independent pixel replacement by uniform random values",
        "seed": args.seed,
        "rates": result_rates,
        "conditions": CONDITION_ORDER,
    }
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
