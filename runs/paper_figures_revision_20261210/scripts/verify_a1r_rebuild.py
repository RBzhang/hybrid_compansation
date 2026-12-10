r"""A1-R: verify the rebuilt SFP cache matches the dataset's actual inputs.

The revision requires the SFP variant to reproduce the shipped baseline, so the
rebuilt cache must be compared against what ``AnalogWindowDataset`` really returns
for the same frames -- including the Key-hit neighbour substitution.

Samples 60 frames spread over the five rates and 27 scenes; reports, per slot type
(digital / analog / Key), the maximum absolute difference and the fraction of
bit-identical pixels, and writes verification.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from analog_data import SPLITS, AnalogWindowDataset, analog_collate, key_indices  # noqa: E402

RATES = (100, 200, 300, 400, 500)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="rev_work/cache/a1r/cache")
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--out", default="rev_work/results/A1R")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scenes = [int(name) for name in SPLITS["test"]]
    local_of = {scene: index for index, scene in enumerate(scenes)}
    rng = np.random.default_rng(20261210)

    records = []
    for rate in RATES:
        dataset = AnalogWindowDataset(
            split="test", rates=[rate], gop=10, crop_size=0, train=False,
            cache_root="data/analog_cache", restored_root="data/analog_restored",
            warped_root="data/analog_warped", use_clean_keys=True,
            neighbor_offsets=(-3, -2, -1, 1, 2, 3), prealigned=True, preload=False,
        )
        arrays = np.load(Path(args.cache) / f"aligned_sfp_{rate}.npy", mmap_mode="r")
        picks = rng.choice(len(dataset.records), size=args.samples // len(RATES), replace=False)
        for pick in picks:
            record = dataset.records[int(pick)]
            scene, _, frame = record
            batch = analog_collate([dataset[int(pick)]])
            local = local_of[int(scene)]
            rebuilt = np.array(arrays[local, frame]).astype(np.int16)[:, None]  # [8,1,H,W]
            shipped = np.concatenate([
                batch["neighbors"][0].numpy().astype(np.int16),
                batch["keys"][0].numpy().astype(np.int16),
            ], axis=0)
            if rebuilt.shape != shipped.shape:
                raise SystemExit(f"shape mismatch {rebuilt.shape} vs {shipped.shape}")
            prev_key, next_key, _ = key_indices(frame, 10)
            for slot in range(rebuilt.shape[0]):
                if slot >= 6:
                    kind = "key"
                else:
                    position = int(min(max(frame + (-3, -2, -1, 1, 2, 3)[slot], 0), 99))
                    kind = "digital_neighbour" if position in (prev_key, next_key) else "analog_neighbour"
                difference = np.abs(rebuilt[slot] - shipped[slot])
                records.append({
                    "rate": rate, "scene": scene, "frame": frame, "slot": slot, "kind": kind,
                    "max_abs_diff": int(difference.max()),
                    "identical_fraction": float((difference == 0).mean()),
                })

    summary = {"samples": len(records), "by_kind": {}}
    for kind in sorted({row["kind"] for row in records}):
        subset = [row for row in records if row["kind"] == kind]
        summary["by_kind"][kind] = {
            "slots": len(subset),
            "max_abs_diff": max(row["max_abs_diff"] for row in subset),
            "min_identical_fraction": round(min(row["identical_fraction"] for row in subset), 6),
            "mean_identical_fraction": round(
                float(np.mean([row["identical_fraction"] for row in subset])), 6),
        }
    summary["overall"] = {
        "max_abs_diff": max(row["max_abs_diff"] for row in records),
        "mean_identical_fraction": round(
            float(np.mean([row["identical_fraction"] for row in records])), 6),
    }
    summary["verdict"] = (
        "rebuilt SFP cache reproduces the dataset inputs bit-for-bit"
        if summary["overall"]["max_abs_diff"] == 0 else
        "rebuilt cache differs from the dataset inputs; see by_kind"
    )
    (out / "verification.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
