r"""P1-B: scene-cluster bootstrap for the D2 (U1, 27 test scenes) error-structure table.

Reads the per-scene means written by ``analyze_multi_channel_error_structure.py
--scene-csv`` and bootstraps the paired difference raw->SFP and SFP->PRAF for
each metric (5,000 draws, seed 20261213, scenes resampled jointly across the
five attenuation conditions).

Output: ``revision_20261214/metrics/error_structure_ci.csv``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

REV = Path("runs/attenuation_300ksps_20261213/revision_20261214")
SCENES_CSV = REV / "metrics" / "error_structure_scenes.csv"
OUT = REV / "metrics" / "error_structure_ci.csv"
METRICS = ("residual_lag1_horizontal", "residual_lag1_vertical", "row_mean_error_sd_gray",
           "rmse_low_gray", "rmse_high_gray", "temporal_difference_error_gray")
CONDS = ["att_r300_a000", "att_r300_a060", "att_r300_a070", "att_r300_a080", "att_r300_a090"]


def main() -> None:
    rows = list(csv.DictReader(SCENES_CSV.open(encoding="utf-8")))
    data = {}
    for row in rows:
        data[(row["condition_id"], row["method"], row["scene"])] = {
            metric: (float(row[metric]) if row[metric] not in ("", "None") else np.nan)
            for metric in METRICS
        }
    scenes = sorted({row["scene"] for row in rows})
    rng = np.random.default_rng(20261213)
    out = []
    for name, first, second in (("sfp_minus_raw", "raw", "sfp"),
                                ("praf_minus_sfp", "sfp", "praf")):
        draws = []
        per_scene = np.zeros((len(scenes), len(CONDS), len(METRICS)))
        for scene_index, scene in enumerate(scenes):
            for condition_index, cid in enumerate(CONDS):
                a = data.get((cid, first, scene))
                b = data.get((cid, second, scene))
                if a and b:
                    per_scene[scene_index, condition_index] = [
                        b[metric] - a[metric] for metric in METRICS
                    ]
                else:
                    per_scene[scene_index, condition_index] = np.nan
        for _ in range(5000):
            indices = rng.integers(0, len(scenes), len(scenes))
            draws.append(np.nanmean(per_scene[indices], axis=(0, 1)))
        draws = np.asarray(draws)
        mean = np.nanmean(per_scene, axis=(0, 1))
        for metric_index, metric in enumerate(METRICS):
            out.append({
                "comparison": name, "metric": metric,
                "condition_equal": True,
                "mean_change": float(mean[metric_index]),
                "ci95_lo": float(np.nanpercentile(draws[:, metric_index], 2.5)),
                "ci95_hi": float(np.nanpercentile(draws[:, metric_index], 97.5)),
                "scenes": len(scenes), "iterations": 5000, "seed": 20261213,
            })
        # per-condition too
        for condition_index, cid in enumerate(CONDS):
            scene_draws = per_scene[:, condition_index, :]
            for metric_index, metric in enumerate(METRICS):
                d = [np.nanmean(scene_draws[rng.integers(0, len(scenes), len(scenes)), metric_index])
                     for _ in range(2000)]
                out.append({
                    "comparison": name, "metric": metric, "condition_equal": False,
                    "condition_id": cid,
                    "mean_change": float(np.nanmean(scene_draws[:, metric_index])),
                    "ci95_lo": float(np.nanpercentile(d, 2.5)),
                    "ci95_hi": float(np.nanpercentile(d, 97.5)),
                    "scenes": len(scenes), "iterations": 2000, "seed": 20261213,
                })
    fields = ["comparison", "metric", "condition_equal", "condition_id", "mean_change",
              "ci95_lo", "ci95_hi", "scenes", "iterations", "seed"]
    for record in out:
        record.setdefault("condition_id", "")
    with OUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out)
    print("wrote", OUT, len(out), "rows")


if __name__ == "__main__":
    main()
