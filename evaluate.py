from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import MetaIoTFrameDataset, add_batch_key_diffs, collate_records, CONDITION_ORDER
from losses import ms_ssim_per_sample, ssim_per_sample
from models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", required=True, choices=("nafnet", "b0", "b1", "b2", "b3", "b4", "ref", "b5", "warp", "refwarp", "b6"))
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--condition", default="all")
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache-size", type=int, default=1024)
    parser.add_argument("--array-cache-root", default=None)
    parser.add_argument("--key-source", choices=("noisy", "clean"), default="noisy")
    parser.add_argument("--non-key-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    dataset = MetaIoTFrameDataset(
        args.data_root,
        split=args.split,
        crop_size=args.crop_size,
        train=False,
        conditions=None if args.condition == "all" else [args.condition],
        compute_key_diffs=False,
        load_keys=args.model not in {"b0", "nafnet"},
        cache_size=args.cache_size,
        array_cache_root=args.array_cache_root,
        key_source=args.key_source,
        non_key_only=args.non_key_only,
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
    totals: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {
            "psnr": [], "mae": [], "ssim": [], "ms_ssim": [],
            "input_psnr": [], "input_mae": [], "input_ssim": [], "input_ms_ssim": [],
        }
    )
    with torch.no_grad():
        for batch in loader:
            noisy = batch["noisy"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)
            prev_key = batch["prev_key"].to(device, non_blocking=True)
            next_key = batch["next_key"].to(device, non_blocking=True)
            meta = batch["meta"].to(device, non_blocking=True)
            if args.model in {"b3", "b4", "ref", "b5", "warp", "refwarp", "b6"}:
                diff_batch = {
                    "noisy": noisy,
                    "prev_key": prev_key,
                    "next_key": next_key,
                    "meta": meta,
                }
                add_batch_key_diffs(diff_batch)
                meta = diff_batch["meta"]
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.float32,
                enabled=device.type == "cuda",
            ):
                output = model(noisy, prev_key, next_key, meta)
            error = output["restored"] - clean
            input_error = noisy - clean
            mse = error.pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
            input_mse = input_error.pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
            psnr = 10.0 * torch.log10(1.0 / mse)
            input_psnr = 10.0 * torch.log10(1.0 / input_mse)
            mae = error.abs().flatten(1).mean(dim=1)
            input_mae = input_error.abs().flatten(1).mean(dim=1)
            ssim = ssim_per_sample(output["restored"], clean)
            ms_ssim = ms_ssim_per_sample(output["restored"], clean)
            input_ssim = ssim_per_sample(noisy, clean)
            input_ms_ssim = ms_ssim_per_sample(noisy, clean)
            for batch_index, (condition, is_key, p, m, ip, im) in enumerate(zip(
                batch["condition"], batch["is_key"], psnr, mae, input_psnr, input_mae
            )):
                group = f"{condition}/" + ("key" if is_key else "non_key")
                totals[group]["psnr"].append(float(p.cpu()))
                totals[group]["mae"].append(float(m.cpu()))
                totals[group]["ssim"].append(float(ssim[batch_index].cpu()))
                totals[group]["ms_ssim"].append(float(ms_ssim[batch_index].cpu()))
                totals[group]["input_psnr"].append(float(ip.cpu()))
                totals[group]["input_mae"].append(float(im.cpu()))
                totals[group]["input_ssim"].append(float(input_ssim[batch_index].cpu()))
                totals[group]["input_ms_ssim"].append(float(input_ms_ssim[batch_index].cpu()))
    result = {
        "model": args.model,
        "split": args.split,
        "checkpoint": str(args.checkpoint),
        "groups": {
            key: {
                "count": len(values["psnr"]),
                "psnr_mean": sum(values["psnr"]) / len(values["psnr"]),
                "mae_mean": sum(values["mae"]) / len(values["mae"]),
                "ssim_mean": sum(values["ssim"]) / len(values["ssim"]),
                "ms_ssim_mean": sum(values["ms_ssim"]) / len(values["ms_ssim"]),
                "input_psnr_mean": sum(values["input_psnr"]) / len(values["input_psnr"]),
                "input_mae_mean": sum(values["input_mae"]) / len(values["input_mae"]),
                "input_ssim_mean": sum(values["input_ssim"]) / len(values["input_ssim"]),
                "input_ms_ssim_mean": sum(values["input_ms_ssim"]) / len(values["input_ms_ssim"]),
            }
            for key, values in sorted(totals.items())
        },
        "conditions": CONDITION_ORDER,
    }
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
