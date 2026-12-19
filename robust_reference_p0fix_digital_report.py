r"""Fair digital baseline tables: val candidates/OOF, test B4 per rate and oracle diagnostics."""

from __future__ import annotations

import csv
import json
import time

import numpy as np

from robust_reference_build import write_json
from robust_reference_digital import beta_path, load_features, selected_path
from robust_reference_metrics import aggregate, metrics_uint8
from robust_reference_reports import read_per_frame
from robust_reference_spec import CLEAN, CONDITIONS, RUN, SCENES, TEST_CONFIGS, config_name, digital_path, median_ref_path, sfp_eval_path


def main():
    dcfg = json.loads((RUN / "configs" / "digital_select.json").read_text(encoding="utf-8"))
    tab = read_per_frame()
    full = {(r["cfg"], r["arm"]): r for r in csv.DictReader((RUN / "full_video.csv").open())}
    ref = {(r["cfg"], r["arm"]): r for r in csv.DictReader((RUN / "reference_only.csv").open())}
    non = {(r["cfg"], r["arm"]): r for r in csv.DictReader((RUN / "nonreference_only.csv").open())}
    val_rows = []
    for key in ("1M", "2M", "3M", "4M"):
        d = dcfg["rates"][key]
        val_rows.append({"rate": CONDITIONS[key].rate_mbps, "key": key,
                         "raw_pooled_psnr": d["raw_full_pooled_psnr"], "raw_ssim": d["raw_ssim"],
                         "median3_pooled_psnr": d["median3_full_pooled_psnr"], "median3_ssim": d["median3_ssim"],
                         "frames_raw_better": d["frames_raw_better"], "frames_median_better": d["frames_median_better"],
                         "config_level_choice": d.get("config_level_choice", "median3"),
                         "frozen_choice": d.get("frozen_choice_1M", "median3"),
                         "oof_1M_pooled_psnr": d.get("oof", {}).get("oof_full_pooled_psnr", ""),
                         "oof_1M_ssim": d.get("oof", {}).get("oof_ssim", ""),
                         "gt_oracle_raw_or_median_pooled_psnr": d["gt_oracle_raw_or_median_full_pooled_psnr"],
                         "gt_oracle_raw_or_median_ssim": d["gt_oracle_raw_or_median_ssim"],
                         "beta_oracle_mean": d["beta_oracle_mean"]})
    with (RUN / "digital_select_val.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(val_rows[0])); w.writeheader(); w.writerows(val_rows)
    target = np.asarray(np.load(CLEAN, mmap_mode="r")[np.asarray(SCENES["test"])]).reshape(-1, 240, 320)
    test_rows = []
    bench = {}
    for key in ("1M", "2M", "3M", "4M"):
        cfgname = config_name(key, 10); cond = CONDITIONS[key]
        D = np.asarray(np.load(digital_path("test", key))); M = np.asarray(np.load(median_ref_path("test", key))); Q = np.asarray(np.load(selected_path("test", key)))
        beta = np.load(beta_path("test", key))
        # Runtime of the folded receiver-side linear gate (features already available).
        if key == "1M":
            X, _, _ = load_features("test", key); m = dcfg["rates"][key]["model"]; mean = np.asarray(m["mean"]); scale = np.asarray(m["scale"]); coef = np.asarray(m["coef"])
            started = time.perf_counter()
            for _ in range(20):
                _ = np.clip(float(m["intercept"]) + ((X - mean) / scale) @ coef, 0, 1)
            pred_sec = (time.perf_counter() - started) / 20
        else:
            pred_sec = 0.0
        # GT oracle is diagnostic only.
        raw = metrics_uint8(D.reshape(-1, 240, 320), target); med = metrics_uint8(M.reshape(-1, 240, 320), target)
        oracle = np.where(raw["mse"][:, None, None] < med["mse"][:, None, None], D.reshape(-1, 240, 320), M.reshape(-1, 240, 320))
        om = metrics_uint8(oracle, target); oa = aggregate(om)
        qm = metrics_uint8(Q.reshape(-1, 240, 320), target)
        row = {"rate_mbps": cond.rate_mbps, "key": key, "cfg": cfgname, "frames": 2700,
               "policy": "frame_adaptive_ridge_beta" if key == "1M" else "median3",
               "beta_mean": float(beta.mean()), "beta_std": float(beta.std()), "beta_min": float(beta.min()), "beta_max": float(beta.max()),
               "raw_or_low_trust_rate_beta_lt_0.5": float(np.mean(beta < .5)), "median_rate_beta_ge_0.5": float(np.mean(beta >= .5)),
               "exact_raw_rate_beta_eq_0": float(np.mean(beta == 0)), "exact_median_rate_beta_eq_1": float(np.mean(beta == 1)),
               "gt_oracle_raw_or_median_pooled_psnr": oa["pooled_psnr"], "gt_oracle_raw_or_median_ssim": oa["ssim_mean_allframes"],
               "predict_only_seconds_per_frame": pred_sec}
        for arm, label in (("B2_pure_digital_D", "raw"), ("B3_pure_digital_D1median", "median3"), ("B4_D_select_digital", "B4")):
            for setn, tabdict in (("all", full), ("reference", ref), ("nonreference", non)):
                r = tabdict[(cfgname, arm)]
                row[f"{label}_{setn}_pooled_psnr"] = r["pooled_psnr"]; row[f"{label}_{setn}_ssim"] = r["ssim_mean_allframes"]
                row[f"{label}_{setn}_mse"] = r["mean_mse"]
        # Per-frame B4 compared to B2/B3 on the same full 2700 digital frames.
        d = tab["data"][(cfgname, "B4_D_select_digital")]
        for base, label in (("B2_pure_digital_D", "B2"), ("B3_pure_digital_D1median", "B3")):
            bm = tab["data"][(cfgname, base)]["mse"]
            row[f"B4_vs_{label}_per_frame_win_rate"] = float(np.mean(d["mse"] < bm))
            row[f"B4_vs_{label}_per_frame_loss_rate"] = float(np.mean(d["mse"] > bm))
            row[f"B4_vs_{label}_per_frame_tie_rate"] = float(np.mean(d["mse"] == bm))
            r = next(x for x in csv.DictReader((RUN / "paired_ci.csv").open()) if x["cfg"] == cfgname and x["contrast"] == f"B4-{label}" and x["set"] == "all")
            row[f"B4_minus_{label}_pooled_diff"] = r["pooled_psnr_diff"]; row[f"B4_minus_{label}_ci_low"] = r["pooled_psnr_ci_low"]; row[f"B4_minus_{label}_ci_high"] = r["pooled_psnr_ci_high"]
            row[f"B4_minus_{label}_ssim_diff"] = r["ssim_diff"]
        test_rows.append(row); bench[key] = pred_sec
    with (RUN / "digital_select_test.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(test_rows[0])); w.writeheader(); w.writerows(test_rows)
    write_json(RUN / "audit" / "digital_selector_runtime.json",
               {"predict_only_seconds_per_frame_1M": bench["1M"], "rates_2M_3M_4M": "fixed median3, no learned gate inference",
                "note": "receiver-side selection only uses current frame + JSON + configured bit_rate; median filter costs are included in B4/B3 image processing but not separately benchmarked"})
    print("wrote digital_select_val.csv and digital_select_test.csv")


if __name__ == "__main__":
    main()
