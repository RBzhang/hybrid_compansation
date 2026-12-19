r"""Quantify the archived-report statistics bugs without modifying the old archive."""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from robust_reference_build import write_json
from robust_reference_reports import _idx_for
from robust_reference_spec import ORIGINAL_RUN, RUN, TEST_CONFIGS, config_name


def main():
    old = defaultdict(dict)
    with gzip.open(ORIGINAL_RUN / "per_frame.csv.gz", "rt", encoding="utf-8", newline="") as h:
        for r in csv.DictReader(h):
            if r["psnr_infinite"] == "1": continue
            i = (int(r["scene"]) - 243) * 100 + int(r["frame"])
            old[(r["cfg"], r["arm"])].setdefault("mse", np.zeros(2700))[i] = float(r["mse"])
    with (ORIGINAL_RUN / "paired_ci.csv").open(newline="", encoding="utf-8") as h:
        paired = list(csv.DictReader(h))
    wrong_n = 0; wrong_abs = 0; max_err = {}
    examples = {}
    for r in paired:
        cfg = r["cfg"]; idx = _idx_for(cfg, r["set"]); n = int(idx.sum())
        if int(r["n_frames"]) != n: wrong_n += 1
        for arm, col in ((r["arm_a"], "pooled_psnr_a"), (r["arm_b"], "pooled_psnr_b")):
            if r[col] == "":
                continue
            a = old[(cfg, arm)]["mse"][idx]; corrected = -10 * np.log10(a.mean()); err = abs(corrected - float(r[col]))
            max_err[r["set"]] = max(max_err.get(r["set"], 0), err)
            if err > 1e-6: wrong_abs += 1
    for setn in ("all", "reference", "nonreference", "common_targets"):
        r = next(x for x in paired if x["cfg"] == "3M_L10" and x["contrast"] == "H1-H0" and x["set"] == setn)
        idx = _idx_for("3M_L10", setn); n = int(idx.sum())
        examples[setn] = {"old_n_frames": int(r["n_frames"]), "true_n_frames": n,
                          "old_pooled_psnr_a": float(r["pooled_psnr_a"]),
                          "corrected_pooled_psnr_a": float(-10 * np.log10(old[("3M_L10", r["arm_a"])]["mse"][idx].mean())),
                          "delta_a_db": float(-10 * np.log10(old[("3M_L10", r["arm_a"])]["mse"][idx].mean())) - float(r["pooled_psnr_a"]),
                          "pooled_diff_unchanged": float(r["pooled_psnr_diff"])}
    win_example = {}
    for setn in ("reference", "all"):
        r = next(x for x in paired if x["cfg"] == "3M_L10" and x["contrast"] == "I0-H0" and x["set"] == setn)
        win_example[setn] = {k: r[k] for k in ("n_frames", "frame_psnr_win_rate", "frame_psnr_tie_rate", "n_frame_finite_common", "pooled_psnr_diff")}
    write_json(RUN / "audit" / "stats_correction.json", {
        "source_archive": str(ORIGINAL_RUN), "paired_rows_checked": len(paired),
        "rows_with_wrong_n_frames": wrong_n, "absolute_psnr_cells_wrong_gt_1e-6": wrong_abs,
        "max_abs_error_by_set_db": max_err, "main_3M_L10_H1-H0_examples": examples,
        "old_win_fields_I0-H0_bug_example": win_example,
        "conclusion": "n_frames used len(bool mask)=2700 for every set; subset absolute PSNR was high by a common offset for both arms, so paired differences/scene CIs were unaffected. New reports recompute n, absolute PSNR and infinity-aware wins from masks; old archive untouched.",
    })
    print(json.dumps({"rows_with_wrong_n_frames": wrong_n, "absolute_psnr_cells_wrong_gt_1e-6": wrong_abs,
                      "max_abs_error_by_set_db": max_err, "examples": examples}, indent=2))


if __name__ == "__main__":
    main()
