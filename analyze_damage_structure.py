r"""Spatial structure of the damage: is it uniform noise or localised corruption?

For each condition, measure on the test No-Key frames:

* the global error level (MAE in 8-bit levels),
* the fraction of pixels with a large error (> 0.1 and > 0.2 in [0,1] units),
* the spatial concentration: how much of the total error energy sits in the worst
  1% / 5% of pixels,
* the 8x8 block-wise PSNR spread (uniform noise -> narrow spread; bursty damage ->
  a long tail of destroyed blocks).

If a condition is locally corrupted, an explicit mask + copy-from-reference fusion
can beat any single-frame denoiser by a large margin; if it is uniform noise, the
reference carries little that averaging cannot already do.

    & $py .\analyze_damage_structure.py --cache data/array_cache_severe `
        --conditions=-50dB,-70dB,wireless --out runs/damage_structure.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/metaiot_received_dataset")
    parser.add_argument("--metadata-dir", default=None)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--conditions", default="-50dB,-70dB,wireless")
    parser.add_argument("--extra-cache", action="append", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def block_psnr(error: np.ndarray, block: int = 16) -> np.ndarray:
    height, width = error.shape
    values = []
    for top in range(0, height - block + 1, block):
        for left in range(0, width - block + 1, block):
            patch = error[top : top + block, left : left + block]
            values.append(10.0 * np.log10(255.0**2 / max(float(np.mean(patch.astype(np.float64) ** 2)), 1e-9)))
    return np.asarray(values)


def main() -> None:
    args = parse_args()
    metadata_dir = Path(args.metadata_dir) if args.metadata_dir else Path(args.data_root) / "metadata"
    roots = [Path(args.cache)] + [Path(path) for path in (args.extra_cache or [])]
    clean = np.load(Path(args.cache) / "clean.npy", mmap_mode="r")
    result: dict[str, object] = {}
    for condition in [part for part in args.conditions.split(",") if part.strip()]:
        noisy_path = None
        for root in roots:
            candidate = root / "noisy" / f"{condition}.npy"
            if candidate.exists():
                noisy_path = candidate
                break
        if noisy_path is None:
            print(f"skip {condition}: no array cache")
            continue
        noisy = np.load(noisy_path, mmap_mode="r")
        records = [
            record
            for record in read_jsonl(metadata_dir / f"{args.split}.jsonl")
            if record["condition"] == condition and not bool(record["is_key"])
        ]
        mae, frac_01, frac_02, top1, top5, block_spread = [], [], [], [], [], []
        for record in records:
            sequence, frame = int(record["sequence_id"]), int(record["frame"])
            target = np.asarray(clean[sequence, frame], dtype=np.float32)
            received = np.asarray(noisy[sequence, frame], dtype=np.float32)
            error = np.abs(received - target) / 255.0
            flat = np.sort(error.reshape(-1))[::-1]
            total_energy = float((error**2).sum())
            mae.append(float(error.mean() * 255.0))
            frac_01.append(float((error > 0.1).mean()))
            frac_02.append(float((error > 0.2).mean()))
            top1.append(float((flat[: max(len(flat) // 100, 1)] ** 2).sum() / max(total_energy, 1e-12)))
            top5.append(float((flat[: max(len(flat) // 20, 1)] ** 2).sum() / max(total_energy, 1e-12)))
            values = block_psnr(np.abs(received - target))
            block_spread.append(float(np.percentile(values, 5)))
        result[condition] = {
            "count": len(records),
            "mae_levels": float(np.mean(mae)),
            "frac_pixels_error_gt_0.1": float(np.mean(frac_01)),
            "frac_pixels_error_gt_0.2": float(np.mean(frac_02)),
            "energy_share_worst_1pct": float(np.mean(top1)),
            "energy_share_worst_5pct": float(np.mean(top5)),
            "block16_psnr_p5": float(np.mean(block_spread)),
        }
        print(
            f"{condition:<9} MAE={result[condition]['mae_levels']:.2f} "
            f">0.1:{result[condition]['frac_pixels_error_gt_0.1']:.3f} "
            f">0.2:{result[condition]['frac_pixels_error_gt_0.2']:.3f} "
            f"E(1%)={result[condition]['energy_share_worst_1pct']:.3f} "
            f"E(5%)={result[condition]['energy_share_worst_5pct']:.3f} "
            f"blockP5={result[condition]['block16_psnr_p5']:.1f}",
            flush=True,
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
