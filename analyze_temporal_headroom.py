r"""Temporal reference quality and classical baselines.

Two cheap CPU measurements that bound what a reference-based or classical
approach could contribute:

1. ``PSNR(clean[t-k], clean[t])`` for k = 1..10 — how much a clean reference
   frame tells you about the target frame as a function of temporal distance.
   Independent of the damage condition because the clean content is shared.
2. Classical baselines on the degraded frame of one condition: identity, 3x3 box
   mean and 5x5 Gaussian blur, to show the level a trivial spatial smoother
   reaches.

Example
-------
    & $py .\analyze_temporal_headroom.py `
        --data-root data/metaiot_received_dataset `
        --cache data/array_cache_severe --condition=-70dB `
        --out runs/fidelity_2026_11_25/temporal_headroom.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data import read_jsonl

K_VALUES = (1, 2, 3, 5, 10)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--condition", default="-70dB")
    parser.add_argument("--split", default="test")
    parser.add_argument("--metadata-dir", default=None)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def psnr(mse: np.ndarray) -> float:
    return float(10.0 * np.log10(1.0 / max(mse, 1e-10)))


def box_blur(image: np.ndarray, size: int) -> np.ndarray:
    pad = size // 2
    padded = np.pad(image, pad, mode="edge")
    kernel = np.ones((size, size), dtype=np.float32) / (size * size)
    height, width = image.shape
    out = np.zeros_like(image)
    for dy in range(size):
        for dx in range(size):
            out += kernel[dy, dx] * padded[dy : dy + height, dx : dx + width]
    return out


def gaussian_blur(image: np.ndarray, size: int = 5, sigma: float = 1.5) -> np.ndarray:
    coords = np.arange(size) - (size - 1) / 2.0
    kernel_1d = np.exp(-(coords**2) / (2 * sigma * sigma))
    kernel_1d /= kernel_1d.sum()
    kernel = np.outer(kernel_1d, kernel_1d)
    pad = size // 2
    padded = np.pad(image, pad, mode="edge")
    height, width = image.shape
    out = np.zeros_like(image)
    for dy in range(size):
        for dx in range(size):
            out += kernel[dy, dx] * padded[dy : dy + height, dx : dx + width]
    return out


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    metadata_dir = Path(args.metadata_dir) if args.metadata_dir else data_root / "metadata"
    records = [
        record
        for record in read_jsonl(metadata_dir / f"{args.split}.jsonl")
        if record["condition"] == args.condition and not bool(record["is_key"])
    ]
    clean = np.load(Path(args.cache) / "clean.npy", mmap_mode="r")
    noisy = np.load(Path(args.cache) / "noisy" / f"{args.condition}.npy", mmap_mode="r")

    reference: dict[int, list[float]] = {k: [] for k in K_VALUES}
    baseline = {"identity": [], "box3": [], "gaussian5": []}
    for record in records:
        sequence = int(record["sequence_id"])
        frame = int(record["frame"])
        target = np.asarray(clean[sequence, frame], dtype=np.float32) / 255.0
        degraded = np.asarray(noisy[sequence, frame], dtype=np.float32) / 255.0
        for k in K_VALUES:
            previous = np.asarray(clean[sequence, max(frame - k, 0)], dtype=np.float32) / 255.0
            reference[k].append(psnr(float(np.mean((previous - target) ** 2))))
        baseline["identity"].append(psnr(float(np.mean((degraded - target) ** 2))))
        baseline["box3"].append(psnr(float(np.mean((box_blur(degraded, 3) - target) ** 2))))
        baseline["gaussian5"].append(psnr(float(np.mean((gaussian_blur(degraded) - target) ** 2))))

    result = {
        "condition": args.condition,
        "split": args.split,
        "count": len(records),
        "note": "PSNR of clean[t-k] against clean[t]; identical for every damage condition",
        "temporal_reference_psnr": {
            str(k): {"mean": float(np.mean(values)), "p5": float(np.percentile(values, 5))}
            for k, values in reference.items()
        },
        "classical_baselines": {
            name: {"mean": float(np.mean(values))} for name, values in baseline.items()
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
