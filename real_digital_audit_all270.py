r"""Verify the source metrics on all 270 scenes against the upstream table (7x7 SSIM)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from real_digital_audit import CONDITIONS, GT_ROOT, ROOT as RAW, RUN, load_img, ssim7_batch

AUDIT = RUN / "audit"


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for name, rate, att in CONDITIONS:
        ps, ss = [], []
        for start in range(0, 270, 15):
            scenes = [f"{i:03d}" for i in range(start, min(start + 15, 270))]
            p = np.stack([load_img(RAW / name / sc / f"{f:08d}.bmp") for sc in scenes for f in range(100)]).astype(np.uint8)
            g = np.stack([load_img(GT_ROOT / sc / f"{f:08d}.png") for sc in scenes for f in range(100)]).astype(np.uint8)
            mse = ((p.astype(np.float32) - g.astype(np.float32)) ** 2).mean(axis=(1, 2))
            ps.extend((10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-10))).tolist())
            for i in range(0, len(p), 128):
                ss.extend(ssim7_batch(p[i:i + 128], g[i:i + 128], device).tolist())
        row = {"condition": name, "rate_mbps": rate, "attenuation_db": att, "scenes": 270,
               "frames": len(ps), "psnr_mean": float(np.mean(ps)), "ssim7_mean": float(np.mean(ss))}
        rows.append(row)
        print(name, "psnr %.2f ssim7 %.4f" % (row["psnr_mean"], row["ssim7_mean"]), flush=True)
    with (AUDIT / "source_metrics_all270.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
