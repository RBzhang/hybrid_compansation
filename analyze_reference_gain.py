"""Reference-quality ("Key ceiling") and bucketed-gain analysis.

Two modes:

1. Ceiling mode (no ``--n0-samples``): for every requested condition, measure how
   close the clean previous/next Key frames are to the target No-Key frame. This
   gives the upper bound of what a pure reference-copy strategy could achieve and
   explains why Key gains collapse on lightly damaged conditions.

2. Gain mode (``--n0-samples`` + ``--warp-samples``): join per-frame N0/Warp
   metrics with the reference statistics and report the reference-assisted gain
   bucketed by Key quality, by inter-frame motion, and by future-Key validity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--metadata-dir", default=None)
    parser.add_argument("--clean-cache", required=True, help="array cache root holding clean.npy")
    parser.add_argument(
        "--noisy-cache-root",
        action="append",
        default=None,
        help="extra array cache roots searched for noisy/<condition>.npy (repeatable)",
    )
    parser.add_argument("--condition", default="all")
    parser.add_argument("--n0-samples", default=None)
    parser.add_argument("--warp-samples", default=None)
    parser.add_argument("--warp-label", default="Warp")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def psnr(mse: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(1.0 / np.maximum(mse, 1e-10))


def load_samples(path: str | Path) -> dict[tuple[int, int], dict]:
    rows = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            rows[(int(record["sequence_id"]), int(record["frame"]))] = record
    return rows


def quartile_buckets(values: np.ndarray, label: str) -> list[dict[str, float | str]]:
    edges = np.quantile(values, [0.0, 0.25, 0.5, 0.75, 1.0])
    edges = np.unique(edges)
    buckets = []
    for index in range(len(edges) - 1):
        low, high = edges[index], edges[index + 1]
        mask = (values >= low) & (values <= high if index == len(edges) - 2 else values < high)
        buckets.append(
            {
                "name": label,
                "range": [float(low), float(high)],
                "mask": mask,
            }
        )
    return buckets


def summarize_bucket(name: str, mask: np.ndarray, values: dict[str, np.ndarray]) -> dict[str, object]:
    count = int(mask.sum())
    if count == 0:
        return {"name": name, "count": 0}
    gain = values["gain"][mask]
    return {
        "name": name,
        "count": count,
        "n0_psnr": float(values["n0_psnr"][mask].mean()),
        "warp_psnr": float(values["warp_psnr"][mask].mean()),
        "gain_psnr": float(gain.mean()),
        "win_rate": float((gain > 0).mean()),
        "mean_best_key_psnr": float(values["best_key_psnr"][mask].mean()),
        "mean_motion": float(values["motion"][mask].mean()),
    }


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    metadata_dir = Path(args.metadata_dir) if args.metadata_dir else data_root / "metadata"
    records = read_jsonl(metadata_dir / "test.jsonl")
    if args.condition != "all":
        records = [record for record in records if record["condition"] == args.condition]
    records = [record for record in records if not bool(record["is_key"])]
    clean = np.load(Path(args.clean_cache) / "clean.npy", mmap_mode="r")

    statistics: dict[str, dict[str, np.ndarray]] = {}
    meta_by_key: dict[tuple[str, int, int], dict] = {}
    noisy_arrays: dict[str, np.ndarray] = {}
    search_roots = [Path(args.clean_cache)]
    for extra in args.noisy_cache_root or []:
        path = Path(extra)
        if path not in search_roots:
            search_roots.append(path)

    def noisy_array_path(condition: str) -> Path | None:
        for root in search_roots:
            candidate = root / "noisy" / f"{condition}.npy"
            if candidate.exists():
                return candidate
        return None

    def noisy_frame(condition: str, sequence: int, frame: int, record: dict) -> np.ndarray:
        path = noisy_array_path(condition)
        if path is None:
            # Conditions without an array cache are read from the dataset.
            from PIL import Image

            with Image.open(data_root / record["noisy_path"]) as image:
                return np.asarray(image.convert("L"), dtype=np.float32) / 255.0
        if condition not in noisy_arrays:
            noisy_arrays[condition] = np.load(path, mmap_mode="r")
        array = np.asarray(noisy_arrays[condition][sequence, frame], dtype=np.float32)
        return array / 255.0

    for record in records:
        condition = str(record["condition"])
        sequence = int(record["sequence_id"])
        frame = int(record["frame"])
        target = np.asarray(clean[sequence, frame], dtype=np.float32) / 255.0
        previous = np.asarray(clean[sequence, int(record["prev_key_index"])], dtype=np.float32) / 255.0
        following = np.asarray(clean[sequence, int(record["next_key_index"])], dtype=np.float32) / 255.0
        noisy = noisy_frame(condition, sequence, frame, record)
        mse_prev = float(np.mean((previous - target) ** 2))
        mse_next = float(np.mean((following - target) ** 2))
        stats = statistics.setdefault(condition, {})
        stats.setdefault("best_key_psnr", []).append(float(psnr(min(mse_prev, mse_next))))
        stats.setdefault("prev_key_psnr", []).append(float(psnr(mse_prev)))
        stats.setdefault("next_key_psnr", []).append(float(psnr(mse_next)))
        stats.setdefault("motion", []).append(
            0.5 * (float(np.mean(np.abs(target - previous))) + float(np.mean(np.abs(target - following))))
        )
        stats.setdefault("input_psnr", []).append(float(psnr(float(np.mean((noisy - target) ** 2)))))
        key = (condition, sequence, frame)
        statistics[condition].setdefault("keys", []).append(key)
        meta_by_key[key] = {
            "next_key_valid": int(record.get("next_key_valid", 1)),
            "frame": frame,
        }

    result: dict[str, object] = {
        "protocol": {
            "split": "test",
            "non_key_only": True,
            "reference_source": "clean",
            "psnr_scale": "peak=1 on the full 320x180 frame",
        },
        "conditions": {},
    }
    for condition, stats in sorted(statistics.items()):
        entry = {
            "count": len(stats["best_key_psnr"]),
            "input_psnr": float(np.mean(stats["input_psnr"])) if "input_psnr" in stats else None,
            "prev_key_psnr": float(np.mean(stats["prev_key_psnr"])),
            "next_key_psnr": float(np.mean(stats["next_key_psnr"])),
            "best_key_psnr": float(np.mean(stats["best_key_psnr"])),
            "motion_mean": float(np.mean(stats["motion"])),
        }
        if entry["input_psnr"] is not None:
            entry["key_headroom"] = entry["best_key_psnr"] - entry["input_psnr"]
        result["conditions"][condition] = entry

    if args.n0_samples and args.warp_samples:
        n0 = load_samples(args.n0_samples)
        warp = load_samples(args.warp_samples)
        keys = sorted(set(n0) & set(warp))
        if not keys:
            raise SystemExit("no overlapping samples between the dumps")
        condition = next(iter(n0.values()))["condition"]
        stats = statistics[condition]
        index = {(sequence, frame): i for i, (_, sequence, frame) in enumerate(stats["keys"])}
        needed = [key for key in keys if key in index]
        if not needed:
            raise SystemExit(f"no samples for {condition} could be matched to reference statistics")
        selected = [index[key] for key in needed]
        values = {
            "n0_psnr": np.array([n0[key]["psnr"] for key in needed]),
            "warp_psnr": np.array([warp[key]["psnr"] for key in needed]),
            "best_key_psnr": np.array(stats["best_key_psnr"])[selected],
            "motion": np.array(stats["motion"])[selected],
            "next_key_valid": np.array(
                [meta_by_key[(condition, key[0], key[1])]["next_key_valid"] for key in needed]
            ),
        }
        values["gain"] = values["warp_psnr"] - values["n0_psnr"]
        payload = {
            "condition": condition,
            "count": len(needed),
            "warp_label": args.warp_label,
            "overall": {
                "n0_psnr": float(values["n0_psnr"].mean()),
                "warp_psnr": float(values["warp_psnr"].mean()),
                "gain_psnr": float(values["gain"].mean()),
                "win_rate": float((values["gain"] > 0).mean()),
                "input_psnr_full": float(np.mean(stats["input_psnr"])) if "input_psnr" in stats else None,
                "best_key_psnr_full": float(np.mean(stats["best_key_psnr"])),
            },
            "correlations": {
                "best_key_psnr_vs_gain": float(
                    np.corrcoef(values["best_key_psnr"], values["gain"])[0, 1]
                ),
                "motion_vs_gain": float(np.corrcoef(values["motion"], values["gain"])[0, 1]),
            },
            "buckets_by_best_key_psnr": [
                summarize_bucket(f"key_psnr {bucket['range'][0]:.1f}-{bucket['range'][1]:.1f} dB", bucket["mask"], values)
                for bucket in quartile_buckets(values["best_key_psnr"], "best_key_psnr")
            ],
            "buckets_by_motion": [
                summarize_bucket(
                    f"motion {bucket['range'][0]:.4f}-{bucket['range'][1]:.4f}", bucket["mask"], values
                )
                for bucket in quartile_buckets(values["motion"], "motion")
            ],
            "by_next_key_valid": {
                "valid": summarize_bucket("valid future Key", values["next_key_valid"] == 1, values),
                "invalid": summarize_bucket("no future Key (tail)", values["next_key_valid"] == 0, values),
            },
        }
        result["gain_analysis"] = payload

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
