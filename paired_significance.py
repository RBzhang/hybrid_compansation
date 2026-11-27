from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import CONDITION_ORDER, MetaIoTFrameDataset, add_batch_key_diffs, collate_records
from losses import ms_ssim_per_sample, ms_ssim_std_per_sample, ssim_per_sample
from models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--n0-checkpoint", required=True)
    parser.add_argument("--warp-checkpoint", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--array-cache-root", default=None)
    parser.add_argument("--metadata-dir", default=None)
    parser.add_argument("--preload-arrays", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--n0-model", default="b0")
    parser.add_argument("--warp-model", default="warp")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def metric_batch(restored: torch.Tensor, clean: torch.Tensor) -> dict[str, np.ndarray]:
    error = restored - clean
    mse = error.pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
    psnr = 10.0 * torch.log10(1.0 / mse)
    mae = error.abs().flatten(1).mean(dim=1)
    ssim = ssim_per_sample(restored, clean)
    ms_ssim = ms_ssim_per_sample(restored, clean)
    # Standard 5-scale MS-SSIM, the same metric evaluate.py reports as
    # ``ms_ssim_std_mean``. ``ms_ssim`` above is the legacy 3-scale arithmetic
    # average, kept so old JSONs stay comparable.
    ms_ssim_std = ms_ssim_std_per_sample(restored.float(), clean.float())
    return {
        "psnr_db": psnr.detach().cpu().numpy(),
        "mae": mae.detach().cpu().numpy(),
        "ssim": ssim.detach().cpu().numpy(),
        "ms_ssim": ms_ssim.detach().cpu().numpy(),
        "ms_ssim_std": ms_ssim_std.detach().cpu().numpy(),
    }


def run_model(
    model_name: str,
    checkpoint_path: str,
    loader: DataLoader,
    device: torch.device,
    base: int = 32,
) -> dict[str, np.ndarray]:
    model = build_model(model_name, base=base).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    collected: dict[str, list[np.ndarray]] = {
        "psnr_db": [], "mae": [], "ssim": [], "ms_ssim": [], "ms_ssim_std": []
    }
    with torch.no_grad():
        for batch in loader:
            noisy = batch["noisy"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)
            prev_key = batch["prev_key"].to(device, non_blocking=True)
            next_key = batch["next_key"].to(device, non_blocking=True)
            meta = batch["meta"].to(device, non_blocking=True)
            if model_name in {"b3", "b4", "ref", "b5", "warp", "refwarp", "b6"}:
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
            batch_metrics = metric_batch(output["restored"], clean)
            for key, values in batch_metrics.items():
                collected[key].append(values)
    return {key: np.concatenate(values, axis=0) for key, values in collected.items()}


def bootstrap_ci(delta: np.ndarray, rng: np.random.Generator, draws: int) -> tuple[float, float]:
    if draws <= 0:
        return (float("nan"), float("nan"))
    n = len(delta)
    indices = rng.integers(0, n, size=(draws, n))
    means = delta[indices].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def summarize_delta(delta: np.ndarray, rng: np.random.Generator, draws: int) -> dict[str, float]:
    ci_low, ci_high = bootstrap_ci(delta, rng, draws)
    return {
        "mean": float(delta.mean()),
        "median": float(np.median(delta)),
        "std": float(delta.std(ddof=1)),
        "bootstrap_ci95_low": ci_low,
        "bootstrap_ci95_high": ci_high,
        "win_rate": float((delta > 0).mean()),
        "nonnegative_rate": float((delta >= 0).mean()),
    }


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
    n0 = run_model(args.n0_model, args.n0_checkpoint, loader, device, base=args.base)
    warp = run_model(args.warp_model, args.warp_checkpoint, loader, device, base=args.base)
    rng = np.random.default_rng(args.seed)
    metrics = {}
    for key in ("psnr_db", "ssim", "ms_ssim", "ms_ssim_std", "mae"):
        delta = warp[key] - n0[key]
        metrics[key] = {
            "n": int(delta.size),
            "n0_mean": float(n0[key].mean()),
            "warp_mean": float(warp[key].mean()),
            "delta": summarize_delta(delta, rng, args.bootstrap),
        }
    result = {
        "condition": args.condition,
        "split": args.split,
        "count": len(n0["psnr_db"]),
        "n0_checkpoint": str(args.n0_checkpoint),
        "warp_checkpoint": str(args.warp_checkpoint),
        "protocol": "paired per-frame comparison on identical No-Key test samples",
        "bootstrap_draws": args.bootstrap,
        "metrics": metrics,
        "conditions": CONDITION_ORDER,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
