r"""F3 validation-calibrated ridge gate over receiver-visible frame features.

Only val labels are used to fit this small post-processing gate.  No network
weights are changed.  Metadata-only, image-only and combined feature sets are
compared; the selected parameters are frozen before touching test.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from robust_reference_build import write_json
from robust_reference_features import FEATURE_NAMES, load_features
from robust_reference_spec import (
    CONDITIONS,
    RUN,
    SCENES,
    digital_path,
    median_ref_path,
    praf_pred_path,
    sfp_eval_path,
)

META_FEATURES = {
    "fc_prev", "fc_next", "fc_mean", "fc_min", "fc_absdiff",
    "sync_false_prev", "sync_false_next", "sync_false_sum",
    "predicted_rows_prev", "predicted_rows_next", "predicted_rows_sum",
    "row_corr_mean_min", "row_corr_std_max", "row_corr_min", "clock_abs_ppm_mean",
    "row_half_distance_mean", "filled_rows_min", "filled_pixels_min",
    "dist_prev_norm", "dist_next_norm", "next_valid",
}
RIDGE_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)


def _targets() -> tuple[np.ndarray, np.ndarray]:
    """val A target uint8 and K target uint8 in flat frame order."""
    from robust_reference_spec import CLEAN
    sc = np.asarray(SCENES["val"])
    clean = np.asarray(np.load(CLEAN, mmap_mode="r")[sc]).reshape(-1, 240, 320)
    af = np.array([f % 10 != 0 for f in range(100)])
    aflat = np.tile(af, len(SCENES["val"]))
    return clean[aflat], clean[~aflat]


def _fit_ridge(X: np.ndarray, y: np.ndarray, lam: float):
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale < 1e-8] = 1.0
    Z = (X - mean) / scale
    Z1 = np.column_stack([np.ones(len(Z)), Z])
    reg = np.eye(Z1.shape[1]) * lam
    reg[0, 0] = 0.0
    coef = np.linalg.solve(Z1.T @ Z1 + reg, Z1.T @ y)
    return mean, scale, coef[0], coef[1:]


def _predict(model: dict, X: np.ndarray) -> np.ndarray:
    mean = np.asarray(model["mean"]); scale = np.asarray(model["scale"])
    coef = np.asarray(model["coef"]); intercept = float(model["intercept"])
    return np.clip(intercept + ((X - mean) / scale) @ coef, 0.0, 1.0)


def calibrate(variant: str, key: str = "3M", gop: int = 10) -> dict:
    X, names, scenes, frames = load_features("val", key, gop, variant)
    S = np.load(sfp_eval_path("val")).reshape(-1, 240, 320)[
        np.tile(np.array([f % gop != 0 for f in range(100)]), len(SCENES["val"]))]
    P = np.load(praf_pred_path("val", key, gop, variant)).reshape(-1, 240, 320)[
        np.tile(np.array([f % gop != 0 for f in range(100)]), len(SCENES["val"]))]
    A_u8, K_u8 = _targets()
    G = A_u8.astype(np.float32) / 255.0
    Dk = np.load(digital_path("val", key)).reshape(-1, 240, 320)[~np.tile(
        np.array([f % gop != 0 for f in range(100)]), len(SCENES["val"]))].astype(np.float32) / 255.0
    diff = P - S
    denom = np.sum(diff * diff, axis=(1, 2))
    num = np.sum((G - S) * diff, axis=(1, 2))
    alpha_star = np.where(denom > 1e-12, np.clip(num / np.maximum(denom, 1e-12), 0, 1), 0.0)
    mse_s = np.mean((S - G) ** 2, axis=(1, 2))
    mse_p = np.mean((P - G) ** 2, axis=(1, 2))
    mse_k = np.mean((Dk - K_u8.astype(np.float32) / 255.0) ** 2, axis=(1, 2))
    groups = {
        "metadata_only": [i for i, n in enumerate(names) if n in META_FEATURES],
        "image_only": [i for i, n in enumerate(names) if n not in META_FEATURES],
        "combined": list(range(len(names))),
    }
    out = {"variant": variant, "split_fit": "val", "configuration": f"{key}_L{gop}",
           "n_A_frames": int(len(X)), "n_features": len(names), "feature_names": names,
           "label": "per-frame oracle alpha* for MSE interpolation of frozen SFP and PRAF",
           "label_definition": "clip(<G-S,P-S>/||P-S||^2,0,1); denom=0 -> 0; GT used as val supervision only",
           "alpha_oracle_mean": float(alpha_star.mean()), "alpha_oracle_p0_p50_p100": [float(x) for x in np.percentile(alpha_star, [0, 50, 100])],
           "ridge_grid": list(RIDGE_GRID), "groups": {}}
    # Choose lambda by deterministic scene-grouped 6-fold CV inside val, then refit all val.
    unique_scenes = list(dict.fromkeys(int(s) for s in scenes))
    scene_fold = {s: i % 6 for i, s in enumerate(unique_scenes)}
    folds = np.array([scene_fold[int(s)] for s in scenes])
    for gname, idx in groups.items():
        Xg = X[:, idx]
        cv = {}
        for lam in RIDGE_GRID:
            pred = np.empty(len(X))
            for fold in range(6):
                tr = folds != fold
                mean, scale, intercept, coef = _fit_ridge(Xg[tr], alpha_star[tr], lam)
                pred[~tr] = np.clip(intercept + ((Xg[~tr] - mean) / scale) @ coef, 0, 1)
            yhat = np.clip(S + pred[:, None, None] * diff, 0, 1)
            mse = np.mean((yhat - G) ** 2, axis=(1, 2))
            cv[str(lam)] = {"val_cv_full_pooled_psnr": float(-10 * np.log10((mse.sum() + mse_k.sum()) / (len(mse) + len(mse_k)))),
                            "val_cv_nonref_pooled_psnr": float(-10 * np.log10(mse.mean())),
                            "val_cv_alpha_mean": float(pred.mean())}
        lam_best = max(cv, key=lambda l: (cv[l]["val_cv_full_pooled_psnr"], cv[l]["val_cv_nonref_pooled_psnr"]))
        mean, scale, intercept, coef = _fit_ridge(Xg, alpha_star, float(lam_best))
        alpha_hat = np.clip(intercept + ((Xg - mean) / scale) @ coef, 0, 1)
        mse_hat = np.mean((np.clip(S + alpha_hat[:, None, None] * diff, 0, 1) - G) ** 2, axis=(1, 2))
        model = {
            "group": gname, "selected_features": [names[i] for i in idx], "feature_indices": idx,
            "standardization_mean": mean.tolist(), "standardization_scale": scale.tolist(),
            "intercept": float(intercept), "coef": coef.tolist(), "ridge_lambda": float(lam_best),
            "cv": cv, "alpha_hat_mean": float(alpha_hat.mean()),
            "val_fit_full_pooled_psnr": float(-10 * np.log10((mse_hat.sum() + mse_k.sum()) / (len(mse_hat) + len(mse_k)))),
            "val_fit_nonref_pooled_psnr": float(-10 * np.log10(mse_hat.mean())),
            "val_fit_nonref_mean_psnr": float(np.mean(-10 * np.log10(mse_hat))),
        }
        out["groups"][gname] = model
    best_group = max(out["groups"], key=lambda g: (out["groups"][g]["val_fit_full_pooled_psnr"],
                                                    out["groups"][g]["val_fit_nonref_pooled_psnr"]))
    out["selected_group"] = best_group
    # Promote selected model to top-level fields so inference has one stable format.
    chosen = out["groups"][best_group]
    out["selected_features"] = chosen["selected_features"]
    out["ridge_lambda"] = chosen["ridge_lambda"]
    out["alpha_hat_mean"] = chosen["alpha_hat_mean"]
    out["feature_indices"] = chosen["feature_indices"]
    out["mean"] = chosen["standardization_mean"]
    out["scale"] = chosen["standardization_scale"]
    out["coef"] = chosen["coef"]
    out["intercept"] = chosen["intercept"]
    path = RUN / "configs" / f"gate_{variant}.json"
    write_json(path, out)
    print("gate", variant, "selected", best_group,
          {g: round(m["val_fit_full_pooled_psnr"], 4) for g, m in out["groups"].items()}, flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", default=["D", "D1"])
    args = parser.parse_args()
    for v in args.variants:
        calibrate(v)
