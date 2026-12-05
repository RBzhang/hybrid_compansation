r"""Offline occlusion diagnostic for the -60 dB Tier C failures.

For every test frame, estimate forward-backward (FB) consistency between the
restored target and its six references (four restored neighbours + two clean
Keys). A pixel is "occluded / unreliable" when the FB flow error exceeds a
threshold; the frame-level occlusion fraction is averaged over the references.

Then join with the per-frame PSNR/SSIM dump of the final model and ask: are the
Tier C failures concentrated in high-occlusion frames?

    & $py .\diagnose_occlusion.py --condition -60dB `
        --cache data/array_cache_neg60_transfer `
        --restored-cache data/array_cache_restored_neg60 `
        --samples runs/window_v3_mixed_distill_nofilm_heavy_275k/test_neg60.samples.jsonl `
        --out runs/diagnostics/occlusion_neg60.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from warped_data import WarpedWindowDataset
from window_data import window_collate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/metaiot_received_dataset")
    parser.add_argument("--condition", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--restored-cache", required=True)
    parser.add_argument("--samples", required=True, help="per-frame jsonl from evaluate_window")
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--neighbors", default="-2,-1,1,2")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--border", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=1.0, help="FB error threshold in pixels")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def farneback(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(source, reference, None, 0.5, 3, 21, 5, 7, 1.5, 0)


def warp_field(field: np.ndarray, flow: np.ndarray) -> np.ndarray:
    height, width = field.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    return cv2.remap(
        field,
        grid_x + flow[..., 0],
        grid_y + flow[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def fb_error(target: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    forward = farneback(target, reference)
    backward = farneback(reference, target)
    back_warped = warp_field(backward, forward)
    err = np.sqrt((forward[..., 0] + back_warped[..., 0]) ** 2 +
                  (forward[..., 1] + back_warped[..., 1]) ** 2)
    return err, forward


def valid_mask(shape: tuple[int, int], border: int) -> np.ndarray:
    mask = np.ones(shape, dtype=bool)
    mask[:border] = mask[-border:] = False
    mask[:, :border] = mask[:, -border:] = False
    return mask


def main() -> None:
    args = parse_args()
    offsets = [int(part) for part in args.neighbors.split(",") if part.strip()]
    dataset = WarpedWindowDataset(
        data_root=args.data_root, split=args.split, condition=args.condition,
        cache=args.cache, restored_cache=args.restored_cache,
        neighbor_offsets=offsets, crop_size=0, train=False, prealigned=False,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, collate_fn=window_collate)
    samples = {}
    for line in Path(args.samples).open("r", encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            samples[(int(row["sequence_id"]), int(row["frame"]))] = row

    frames = []
    for batch in loader:
        target = batch["restored"].numpy()          # [B,1,H,W] uint8
        neighbors = batch["neighbors"].numpy()      # [B,K,1,H,W]
        keys = batch["keys"].numpy() if batch.get("keys") is not None else None
        for index in range(target.shape[0]):
            sequence = int(batch["sequence_id"][index])
            frame = int(batch["frame"][index])
            images = [neighbors[index, k, 0] for k in range(neighbors.shape[1])]
            if keys is not None:
                images += [keys[index, k, 0] for k in range(keys.shape[1])]
            fractions = []
            errors = []
            for reference in images:
                err, _ = fb_error(target[index, 0], reference)
                mask = valid_mask(err.shape, args.border)
                fractions.append(float((err[mask] > args.threshold).mean()))
                errors.append(float(err[mask].mean()))
            row = samples.get((sequence, frame))
            if row is None:
                continue
            frames.append({
                "sequence_id": sequence,
                "frame": frame,
                "occlusion_fraction": float(np.mean(fractions)),
                "occlusion_max": float(np.max(fractions)),
                "fb_error": float(np.mean(errors)),
                "psnr": float(row["psnr"]),
                "ssim": float(row["ssim"]),
                "tier_c": bool(row["psnr"] >= 25.0 and row["ssim"] >= 0.90),
            })

    occlusion = np.array([row["occlusion_fraction"] for row in frames])
    fail = np.array([not row["tier_c"] for row in frames])
    psnr = np.array([row["psnr"] for row in frames])
    ssim = np.array([row["ssim"] for row in frames])
    threshold = float(np.quantile(occlusion, 0.75))
    high = occlusion >= threshold
    result = {
        "condition": args.condition,
        "frames": len(frames),
        "fb_threshold_px": args.threshold,
        "occlusion_fraction": {
            "mean": float(occlusion.mean()),
            "median": float(np.median(occlusion)),
            "p75": threshold,
            "p90": float(np.quantile(occlusion, 0.90)),
        },
        "tier_c_failures": int(fail.sum()),
        "tier_c_fail_rate": float(fail.mean()),
        "failure_share_in_high_occlusion": float(fail[high].sum() / max(fail.sum(), 1)),
        "high_occlusion_share_of_frames": float(high.mean()),
        "fail_rate_high_occlusion": float(fail[high].mean()),
        "fail_rate_low_occlusion": float(fail[~high].mean()),
        "mean_occlusion_fail": float(occlusion[fail].mean()) if fail.any() else None,
        "mean_occlusion_pass": float(occlusion[~fail].mean()) if (~fail).any() else None,
        "point_biserial_occlusion_fail": float(np.corrcoef(occlusion, fail.astype(float))[0, 1]),
        "spearman_occlusion_ssim": float(np.corrcoef(
            np.argsort(np.argsort(occlusion)), np.argsort(np.argsort(ssim)))[0, 1]),
        "quartiles": [],
    }
    for lower, upper, label in ((0.0, 0.25, "Q1"), (0.25, 0.50, "Q2"), (0.50, 0.75, "Q3"), (0.75, 1.01, "Q4")):
        low = np.quantile(occlusion, lower)
        up = np.quantile(occlusion, min(upper, 1.0))
        group = (occlusion >= low) & (occlusion <= up)
        result["quartiles"].append({
            "label": label,
            "frames": int(group.sum()),
            "fail_rate": float(fail[group].mean()) if group.any() else None,
            "mean_psnr": float(psnr[group].mean()) if group.any() else None,
            "mean_ssim": float(ssim[group].mean()) if group.any() else None,
        })

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{args.condition}: frames={result['frames']} TierC failures={result['tier_c_failures']} "
          f"({result['tier_c_fail_rate']:.1%})")
    print(f"occlusion mean={result['occlusion_fraction']['mean']:.3f} "
          f"p75={threshold:.3f} p90={result['occlusion_fraction']['p90']:.3f}")
    print(f"failures in top-quartile occlusion: {result['failure_share_in_high_occlusion']:.1%} "
          f"(top quartile is {result['high_occlusion_share_of_frames']:.0%} of frames)")
    print(f"fail rate: high={result['fail_rate_high_occlusion']:.1%} "
          f"low={result['fail_rate_low_occlusion']:.1%} "
          f"corr={result['point_biserial_occlusion_fail']:+.3f}")
    for row in result["quartiles"]:
        print(f"  {row['label']}: n={row['frames']:>4} fail={row['fail_rate']:.1%} "
              f"psnr={row['mean_psnr']:.2f} ssim={row['mean_ssim']:.4f}")


if __name__ == "__main__":
    main()
