from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import CONDITION_ORDER, MetaIoTFrameDataset, add_batch_key_diffs, collate_records
from losses import ms_ssim_per_sample, ms_ssim_std_per_sample, ssim_per_sample
from models import build_model

KEY_DIFF_MODELS = {"b3", "b4", "ref", "b5", "warp", "refwarp", "b6"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--model",
        required=True,
        choices=("nafnet", "b0", "b1", "b2", "b3", "b4", "ref", "b5", "kfm", "warp", "refwarp", "b6"),
    )
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--condition", default="all")
    # crop-size <= 0 evaluates the full 320x180 frame instead of a centre crop.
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
    # Alternative manifest view (e.g. the legacy pre-fix manifest used to
    # reproduce numbers reported before 2026-11-25).
    parser.add_argument("--metadata-dir", default=None)
    parser.add_argument("--preload-arrays", action="store_true")
    # Optional per-frame dump for paired/bucketed analyses.
    parser.add_argument("--per-sample-out", default=None)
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
        metadata_dir=args.metadata_dir,
        preload_arrays=args.preload_arrays,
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
            "psnr": [], "mae": [], "ssim": [], "ms_ssim": [], "ms_ssim_std": [],
            "input_psnr": [], "input_mae": [], "input_ssim": [], "input_ms_ssim": [],
            "input_ms_ssim_std": [],
        }
    )
    per_sample: list[dict[str, float | int | str]] = []
    with torch.no_grad():
        for batch in loader:
            noisy = batch["noisy"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)
            prev_key = batch["prev_key"].to(device, non_blocking=True)
            next_key = batch["next_key"].to(device, non_blocking=True)
            meta = batch["meta"].to(device, non_blocking=True)
            if args.model in KEY_DIFF_MODELS:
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
            ms_ssim_std = ms_ssim_std_per_sample(output["restored"], clean)
            input_ssim = ssim_per_sample(noisy, clean)
            input_ms_ssim = ms_ssim_per_sample(noisy, clean)
            input_ms_ssim_std = ms_ssim_std_per_sample(noisy, clean)
            for batch_index, (condition, is_key, p, m, ip, im) in enumerate(zip(
                batch["condition"], batch["is_key"], psnr, mae, input_psnr, input_mae
            )):
                group = f"{condition}/" + ("key" if is_key else "non_key")
                sample = {
                    "condition": condition,
                    "sequence_id": int(batch["sequence_id"][batch_index]),
                    "frame": int(batch["frame"][batch_index]),
                    "is_key": bool(is_key),
                    "psnr": float(p.cpu()),
                    "mae": float(m.cpu()),
                    "ssim": float(ssim[batch_index].cpu()),
                    "ms_ssim": float(ms_ssim[batch_index].cpu()),
                    "ms_ssim_std": float(ms_ssim_std[batch_index].cpu()),
                    "input_psnr": float(ip.cpu()),
                    "input_mae": float(im.cpu()),
                    "input_ssim": float(input_ssim[batch_index].cpu()),
                    "input_ms_ssim": float(input_ms_ssim[batch_index].cpu()),
                    "input_ms_ssim_std": float(input_ms_ssim_std[batch_index].cpu()),
                }
                for name, value in sample.items():
                    if isinstance(value, float):
                        totals[group][name].append(value)
                if args.per_sample_out:
                    per_sample.append(sample)
    result = {
        "model": args.model,
        "split": args.split,
        "checkpoint": str(args.checkpoint),
        "crop_size": args.crop_size,
        "full_frame": args.crop_size <= 0,
        "metadata_dir": str(args.metadata_dir) if args.metadata_dir else None,
        "key_source": args.key_source,
        "non_key_only": args.non_key_only,
        "groups": {
            key: {
                "count": len(values["psnr"]),
                **{
                    f"{name}_mean": sum(metric_values) / len(metric_values)
                    for name, metric_values in values.items()
                    if metric_values
                },
            }
            for key, values in sorted(totals.items())
        },
        "conditions": CONDITION_ORDER,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.per_sample_out:
        per_sample_path = Path(args.per_sample_out)
        per_sample_path.parent.mkdir(parents=True, exist_ok=True)
        with per_sample_path.open("w", encoding="utf-8") as handle:
            for sample in per_sample:
                handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
