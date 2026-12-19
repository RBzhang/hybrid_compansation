r"""P0-D fair digital denoising: val-calibrated receiver-visible D-select.

The pure digital policy knows only the configured payload bit-rate and legal
current digital frame/receiver JSON.  It never reads GT at selection time.
For 1 Mbps a small ridge beta model is fitted/OOF-validated on val scenes; for
2/3/4 Mbps val shows median3 better on every frame, so the frozen policy uses
median3 there.  Test labels are used only for final scoring and the explicitly
labelled raw-vs-median oracle diagnostic.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path

import numpy as np

from robust_reference_build import sha256_file, write_json
from robust_reference_data import receiver_fields
from robust_reference_metrics import aggregate, metrics_uint8
from robust_reference_spec import (
    CLEAN,
    CONDITIONS,
    DATA,
    FRAMES,
    RUN,
    SCENES,
    digital_path,
    median_ref_path,
    selected_digital_path,
)

IMAGE_FEATURES = [
    "impulse_mae", "impulse_rmse", "impulse_p95", "impulse_p99",
    "impulse_gt0", "impulse_gt1", "impulse_gt2", "impulse_gt4", "impulse_gt8", "impulse_gt16",
    "raw_mean", "raw_std", "med_mean", "med_std", "diff_signed_mean",
    "raw_grad_abs", "med_grad_abs", "grad_abs_diff",
    "raw_zero_frac", "raw_255_frac", "med_zero_frac", "med_255_frac",
]
META_FEATURES = [
    "bit_rate_mbps", "frame_correlation", "row_sync_false_n", "predicted_rows_n",
    "filled_rows", "filled_pixels", "clock_error_ppm", "row_corr_mean", "row_corr_std",
    "row_corr_min", "row_half_distance_mean",
]
FEATURE_NAMES = META_FEATURES + IMAGE_FEATURES


def feature_path(split: str, key: str) -> Path:
    return DATA / "digital_selector" / f"features_{split}_{key}.npz"


def beta_path(split: str, key: str) -> Path:
    return DATA / "digital_selector" / f"beta_{split}_{key}.npy"


def selected_path(split: str, key: str) -> Path:
    return selected_digital_path(split, key)


def build_features(split: str, key: str) -> Path:
    out = feature_path(split, key)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print("skip digital features", split, key); return out
    D = np.load(digital_path(split, key), mmap_mode="r")
    M = np.load(median_ref_path(split, key), mmap_mode="r")
    cond = CONDITIONS[key]
    cols = {n: [] for n in FEATURE_NAMES}
    ids_s, ids_f = [], []
    for local, scene in enumerate(SCENES[split]):
        for frame in range(FRAMES):
            rv = receiver_fields(key, scene, frame)
            d = np.asarray(D[local, frame], dtype=np.float32)
            m = np.asarray(M[local, frame], dtype=np.float32)
            diff = d - m; ad = np.abs(diff)
            ids_s.append(scene); ids_f.append(frame)
            for n in META_FEATURES:
                val = rv[n] if n in rv else (float(cond.rate_mbps) if n == "bit_rate_mbps" else float("nan"))
                cols[n].append(val)
            cols["impulse_mae"].append(float(ad.mean())); cols["impulse_rmse"].append(float(np.sqrt((diff * diff).mean())))
            cols["impulse_p95"].append(float(np.percentile(ad, 95))); cols["impulse_p99"].append(float(np.percentile(ad, 99)))
            for t in (0, 1, 2, 4, 8, 16):
                cols[f"impulse_gt{t}"].append(float(np.mean(ad > t)))
            cols["raw_mean"].append(float(d.mean())); cols["raw_std"].append(float(d.std()))
            cols["med_mean"].append(float(m.mean())); cols["med_std"].append(float(m.std()))
            cols["diff_signed_mean"].append(float(diff.mean()))
            dg = float(np.abs(np.diff(d, axis=0)).mean() + np.abs(np.diff(d, axis=1)).mean())
            mg = float(np.abs(np.diff(m, axis=0)).mean() + np.abs(np.diff(m, axis=1)).mean())
            cols["raw_grad_abs"].append(dg); cols["med_grad_abs"].append(mg); cols["grad_abs_diff"].append(abs(dg - mg))
            cols["raw_zero_frac"].append(float(np.mean(d == 0))); cols["raw_255_frac"].append(float(np.mean(d == 255)))
            cols["med_zero_frac"].append(float(np.mean(m == 0))); cols["med_255_frac"].append(float(np.mean(m == 255)))
    X = np.stack([np.asarray(cols[n], dtype=np.float32) for n in FEATURE_NAMES], axis=1)
    if not np.isfinite(X).all():
        bad = [FEATURE_NAMES[j] for j in range(len(FEATURE_NAMES)) if not np.isfinite(X[:, j]).all()]
        raise RuntimeError(f"non-finite digital features: {bad}")
    np.savez_compressed(out, X=X, names=np.asarray(FEATURE_NAMES), scene=np.asarray(ids_s, dtype=np.int16),
                        frame=np.asarray(ids_f, dtype=np.int16))
    print("digital features", out, X.shape, flush=True)
    return out


def load_features(split: str, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(feature_path(split, key), allow_pickle=False)
    return z["X"].astype(np.float64), z["scene"], z["frame"]


def _ridge_fit(X: np.ndarray, y: np.ndarray, lam: float):
    mean = X.mean(0); scale = X.std(0); scale[scale < 1e-8] = 1.0
    Z = np.column_stack([np.ones(len(X)), (X - mean) / scale])
    reg = np.eye(Z.shape[1]) * lam; reg[0, 0] = 0
    coef = np.linalg.solve(Z.T @ Z + reg, Z.T @ y)
    return mean, scale, float(coef[0]), coef[1:]


def _ridge_pred(model: dict, X: np.ndarray) -> np.ndarray:
    return np.clip(float(model["intercept"]) + ((X - np.asarray(model["mean"])) / np.asarray(model["scale"])) @ np.asarray(model["coef"]), 0, 1)


def _blend(D: np.ndarray, M: np.ndarray, beta: np.ndarray) -> np.ndarray:
    b = np.asarray(beta, dtype=np.float32)[:, None, None]
    out = (1.0 - b) * D.astype(np.float32) + b * M.astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _psnr(mse: float) -> float:
    return float(-10 * np.log10(mse))


def calibrate() -> dict:
    """Fit 1 Mbps beta gate on val only; compare configured raw/median policies."""
    out_path = RUN / "configs" / "digital_select.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for key in ("1M", "2M", "3M", "4M"):
        build_features("val", key)
    clean = np.asarray(np.load(CLEAN, mmap_mode="r")[np.asarray(SCENES["val"])]).reshape(-1, 240, 320)
    grid = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
    result = {"split": "val", "scene_list": list(SCENES["val"]), "features": FEATURE_NAMES,
              "policy": "observable bit_rate: 2/3/4 Mbps -> median3; 1 Mbps -> val-selected rule",
              "rates": {}, "test_labels_used_for_fit": False}
    for key in ("1M", "2M", "3M", "4M"):
        D = np.asarray(np.load(digital_path("val", key))).reshape(-1, 240, 320)
        M = np.asarray(np.load(median_ref_path("val", key))).reshape(-1, 240, 320)
        X, scenes, _ = load_features("val", key)
        raw = metrics_uint8(D, clean); med = metrics_uint8(M, clean)
        G = clean.astype(np.float32) / 255.0
        beta_star = np.zeros(len(X), dtype=np.float32)
        for i in range(len(X)):
            d = D[i].astype(np.float32) / 255.0 - M[i].astype(np.float32) / 255.0
            den = float((d * d).sum()); num = float(((G[i] - M[i].astype(np.float32) / 255.0) * d).sum())
            beta_star[i] = np.clip(num / den, 0, 1) if den > 1e-12 else 1.0
        oracle_q = np.where(raw["mse"][:, None, None] < med["mse"][:, None, None], D, M)
        oracle_m = metrics_uint8(oracle_q, clean)
        info = {
            "frames": len(X), "raw_full_pooled_psnr": aggregate(raw)["pooled_psnr"],
            "median3_full_pooled_psnr": aggregate(med)["pooled_psnr"],
            "raw_ssim": aggregate(raw)["ssim_mean_allframes"], "median3_ssim": aggregate(med)["ssim_mean_allframes"],
            "frames_raw_better": int((raw["mse"] < med["mse"]).sum()),
            "frames_median_better": int((med["mse"] < raw["mse"]).sum()),
            "gt_oracle_raw_or_median_full_pooled_psnr": aggregate(oracle_m)["pooled_psnr"],
            "gt_oracle_raw_or_median_ssim": aggregate(oracle_m)["ssim_mean_allframes"],
            "beta_oracle_mean": float(beta_star.mean()), "beta_oracle_p10_p50_p90": [float(x) for x in np.percentile(beta_star, [10, 50, 90])],
        }
        result["rates"][key] = info
        if key == "1M":
            # scene-grouped out-of-fold selection, then refit all val for freeze.
            unique = list(dict.fromkeys(int(s) for s in scenes)); fold_map = {s: i % 6 for i, s in enumerate(unique)}
            folds = np.array([fold_map[int(s)] for s in scenes])
            cv = {}
            for lam in grid:
                oof = np.empty(len(X))
                for fold in range(6):
                    tr = folds != fold
                    mean, scale, intercept, coef = _ridge_fit(X[tr], beta_star[tr], lam)
                    oof[~tr] = np.clip(intercept + ((X[~tr] - mean) / scale) @ coef, 0, 1)
                Q = _blend(D, M, oof); mm = metrics_uint8(Q, clean)
                cv[str(lam)] = {"oof_full_pooled_psnr": aggregate(mm)["pooled_psnr"], "oof_ssim": aggregate(mm)["ssim_mean_allframes"],
                                "beta_mean": float(oof.mean()), "raw_fraction_beta_lt_0.5": float(np.mean(oof < .5)),
                                "median_fraction_beta_ge_0.5": float(np.mean(oof >= .5))}
            best = max(cv, key=lambda l: (cv[l]["oof_full_pooled_psnr"], cv[l]["oof_ssim"]))
            info["ridge_cv"] = cv; info["selected_lambda"] = float(best); info["oof"] = cv[best]
            # Compare OOF adaptive against val-fixed config policies.
            candidates = {"config_raw": raw, "config_median3": med}
            best_config = "config_raw" if aggregate(raw)["pooled_psnr"] >= aggregate(med)["pooled_psnr"] else "config_median3"
            info["config_level_choice"] = best_config
            # Use adaptive only if out-of-fold beats the best fixed policy; otherwise no test-time adaptation.
            info["adaptive_beats_config_on_val_oof"] = bool(cv[best]["oof_full_pooled_psnr"] > aggregate(candidates[best_config])["pooled_psnr"])
            if info["adaptive_beats_config_on_val_oof"]:
                mean, scale, intercept, coef = _ridge_fit(X, beta_star, float(best))
                info["model"] = {"mean": mean.tolist(), "scale": scale.tolist(), "intercept": intercept,
                                 "coef": coef.tolist(), "ridge_lambda": float(best), "target": "val per-frame scalar beta oracle"}
                info["frozen_choice_1M"] = "frame_adaptive_ridge_beta"
            else:
                info["frozen_choice_1M"] = best_config
        else:
            # Val labels show median wins all frames; retain simple frozen rule.
            info["frozen_choice"] = "median3"
        print("digital val", key, {k: info[k] for k in ("raw_full_pooled_psnr", "median3_full_pooled_psnr", "frames_raw_better", "frames_median_better", "gt_oracle_raw_or_median_full_pooled_psnr")}, flush=True)
    write_json(out_path, result)
    return result


def apply_policy(splits: tuple[str, ...] = ("val", "test")) -> None:
    cfg = json.loads((RUN / "configs" / "digital_select.json").read_text(encoding="utf-8"))
    for split in splits:
        for key in ("1M", "2M", "3M", "4M"):
            build_features(split, key)
            D = np.load(digital_path(split, key), mmap_mode="r"); M = np.load(median_ref_path(split, key), mmap_mode="r")
            n = D.shape[0] * FRAMES
            beta = np.ones(n, dtype=np.float32)
            info = cfg["rates"][key]
            if key == "1M" and info.get("frozen_choice_1M") == "frame_adaptive_ridge_beta":
                X, _, _ = load_features(split, key); beta = _ridge_pred(info["model"], X).astype(np.float32)
            elif key == "1M" and info.get("frozen_choice_1M") == "config_raw":
                beta[:] = 0.0
            bpath = beta_path(split, key); bpath.parent.mkdir(parents=True, exist_ok=True)
            np.save(bpath, beta.reshape(D.shape[0], FRAMES))
            out = selected_path(split, key); out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp.npy")
            arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=D.shape)
            for local in range(D.shape[0]):
                for f in range(FRAMES):
                    b = float(beta[local * FRAMES + f])
                    if b <= 0:
                        arr[local, f] = D[local, f]
                    elif b >= 1:
                        arr[local, f] = M[local, f]
                    else:
                        arr[local, f] = np.clip(np.rint((1 - b) * np.asarray(D[local, f], np.float32) + b * np.asarray(M[local, f], np.float32)), 0, 255).astype(np.uint8)
            arr.flush()
            if getattr(arr, "_mmap", None) is not None:
                arr._mmap.close()
            del arr; gc.collect(); tmp.replace(out)
            write_json(out.with_suffix(".json"), {
                "kind": "D-select_B4_digital_only", "split": split, "key": key, "rate_mbps": CONDITIONS[key].rate_mbps,
                "att_a_db": 90, "scene_list": list(SCENES[split]), "shape": list(D.shape),
                "policy": info.get("frozen_choice_1M", "median3") if key == "1M" else "median3",
                "beta": {"mean": float(beta.mean()), "min": float(beta.min()), "max": float(beta.max()),
                         "raw_rate_beta_lt_0.5": float(np.mean(beta < .5)), "median_rate_beta_ge_0.5": float(np.mean(beta >= .5)),
                         "raw_exact_rate_beta_eq_0": float(np.mean(beta == 0)), "median_exact_rate_beta_eq_1": float(np.mean(beta == 1))},
                "source_D": str(digital_path(split, key)), "source_D_sha256": sha256_file(digital_path(split, key)),
                "source_median3": str(median_ref_path(split, key)), "source_median3_sha256": sha256_file(median_ref_path(split, key)),
                "uses_gt_at_selection": False, "uses_analog": False,
                "sha256": sha256_file(out), "code_commit": __import__("robust_reference_build", fromlist=["git_commit"]).git_commit(),
                "calibration": "val scenes 216-242 only; test evaluated once with frozen policy",
            })
            print("applied D-select", split, key, info.get("frozen_choice_1M", "median3") if key == "1M" else "median3", "beta mean", float(beta.mean()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("calibrate", "apply", "all"))
    a = p.parse_args()
    if a.stage in ("calibrate", "all"):
        calibrate()
    if a.stage in ("apply", "all"):
        apply_policy()
