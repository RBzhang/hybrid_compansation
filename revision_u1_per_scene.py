r"""Per-scene means for the U1 ten-condition density dumps (P0-B1)."""

from __future__ import annotations

import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np

M = Path("runs/attenuation_300ksps_20261213/revision_20261214/metrics")


def main() -> None:
    rows = []
    for level in (5, 10, 20):
        per_scene = defaultdict(list)
        with gzip.open(M / f"u1_per_frame_l{level}.csv.gz", "rt", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                per_scene[(row["condition_id"], row["scene"], row["method"])].append(
                    (float(row["psnr"]), float(row["ssim"]), float(row["mse"]))
                )
        for (condition_id, scene, method), values in sorted(per_scene.items()):
            psnr = np.array([v[0] for v in values])
            ssim = np.array([v[1] for v in values])
            mse = np.array([v[2] for v in values])
            rows.append({
                "L": level, "condition_id": condition_id, "scene": scene, "method": method,
                "frames": len(values), "psnr_mean": float(psnr.mean()),
                "ssim_mean": float(ssim.mean()), "mse_mean": float(mse.mean()),
                "q25_rate": float(((psnr >= 25) & (ssim >= 0.90)).mean()),
            })
    fields = ["L", "condition_id", "scene", "method", "frames", "psnr_mean", "ssim_mean",
              "mse_mean", "q25_rate"]
    with (M / "u1_per_scene.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("wrote u1_per_scene.csv", len(rows), "rows")


if __name__ == "__main__":
    main()
