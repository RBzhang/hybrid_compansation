r"""S0 independent smoke receipt: first two test scenes, separate outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from robust_reference_build import write_json
from robust_reference_metrics import aggregate
from robust_reference_reports import read_per_frame
from robust_reference_spec import CLEAN, RUN, SCENES, praf_pred_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-smoke", action="store_true", help="expect *_smoke.f32.npy receipts from infer --smoke")
    args = parser.parse_args()
    out = RUN / "smoke"; out.mkdir(parents=True, exist_ok=True)
    checks = {}
    for variant in ("D", "D1", "R"):
        official = praf_pred_path("test", "3M", 10, variant)
        smoke = official.with_name(official.stem + "_smoke.f32.npy")
        if args.run_smoke:
            if not smoke.exists():
                raise FileNotFoundError(f"run robust_reference_infer.py --split test --configs 3M_L10 --variants {variant} --smoke first")
            a = np.load(smoke, mmap_mode="r"); b = np.load(official, mmap_mode="r")
            checks[variant] = {"shape": list(a.shape), "exact_equal_official_first2": bool(np.array_equal(a, b[:2])),
                               "max_abs_diff": float(np.abs(a - b[:2]).max())}
            if not checks[variant]["exact_equal_official_first2"]:
                raise RuntimeError(f"smoke prediction differs from official first two scenes: {variant}")
    tab = read_per_frame()
    cfg = "3M_L10"
    # main baseline regression vs the archived previous round (full-video pooled / nonref mean)
    full = tab["data"][(cfg, "H0_D+PRAF(D)")]["mse"]
    nonref_idx = np.tile(np.array([f % 10 != 0 for f in range(100)]), 27)
    new_full = float(-10 * np.log10(full.mean()))
    new_nonref = float(np.mean(-10 * np.log10(full[nonref_idx])))
    old_full = 21.94288502337834
    old_nonref = 23.147331275720165  # previous --hybrid_nonref_rows PSNR mean, checked below from raw CSV
    import gzip
    vals = []
    with gzip.open(RUN.parent / "real_digital_reference_20261218" / "metrics" / "_hybrid_nonref_rows.csv.gz", "rt", encoding="utf-8", newline="") as h:
        for r in csv.DictReader(h):
            if r["ref_condition"] == "digital_3Mbps_90dB" and r["arm"] == "hybrid_measured" and int(r["L"]) == 10:
                vals.append(float(r["psnr"]))
    old_nonref = float(np.mean(vals))
    # Old full-video csv pooled directly.
    with (RUN.parent / "real_digital_reference_20261218" / "full_video.csv").open(encoding="utf-8") as h:
        for r in csv.DictReader(h):
            if r["ref_condition"] == "digital_3Mbps_90dB" and int(r["L"]) == 10 and r["arm"] == "hybrid_measured":
                old_full = float(r["pooled_psnr"])
    summary = {
        "kind": "S0 independent smoke receipt", "configuration": cfg,
        "scenes": [243, 244], "frames_per_scene": 100,
        "smoke_vs_official": checks,
        "baseline_regression_H0": {
            "new_full_video_pooled_psnr": new_full, "previous_full_video_pooled_psnr": old_full,
            "full_abs_diff_db": abs(new_full - old_full),
            "new_nonref_mean_psnr": new_nonref, "previous_nonref_mean_psnr": old_nonref,
            "nonref_abs_diff_db": abs(new_nonref - old_nonref),
            "within_0.02_db": bool(abs(new_full - old_full) < .02 and abs(new_nonref - old_nonref) < .02),
        },
        "val_calibration_receipt": json.loads((RUN / "configs" / "val_calibration.json").read_text()),
        "note": "Smoke outputs have separate *_smoke names. Val is used for calibration; test labels are only used for final scoring/oracles.",
    }
    write_json(out / "summary.json", summary)
    smoke_text = "\n".join([f"smoke_vs_official {k}: {v}" for k, v in checks.items()] +
                           [f"H0 new/previous full pooled: {new_full:.6f}/{old_full:.6f}",
                            f"H0 new/previous nonref mean: {new_nonref:.6f}/{old_nonref:.6f}",
                            f"within0.02dB: {summary['baseline_regression_H0']['within_0.02_db']}"]) + "\n"
    (out / "smoke.log").write_text(smoke_text, encoding="utf-8")
    (out / "smoke_output.txt").write_text(smoke_text, encoding="utf-8")
    print(json.dumps(summary["baseline_regression_H0"], indent=2))
    if not summary["baseline_regression_H0"]["within_0.02_db"]:
        raise RuntimeError("H0 baseline did not reproduce previous round within 0.02 dB")


if __name__ == "__main__":
    main()
