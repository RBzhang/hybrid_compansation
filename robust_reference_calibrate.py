r"""Validation-only selections for the robust-reference protocol."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from robust_reference_build import write_json
from robust_reference_spec import (
    BLEND_WEIGHT_GRID,
    CLEAN,
    FRAMES,
    RUN,
    SCENES,
    median_ref_path,
    temporal_ref_path,
    temporal_average_path,
    temporal_legacy_path,
    digital_path,
    praf_pred_path,
    sfp_eval_path,
)


def pooled_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    from robust_reference_build import _uint8_metrics
    m = _uint8_metrics(pred.reshape(-1, 240, 320), target.reshape(-1, 240, 320))
    return {"frames": int(len(m["mse"])), "mean_mse": float(m["mse"].mean()),
            "pooled_psnr": float(10 * np.log10(1.0 / m["mse"].mean())),
            "ssim_mean": float(m["ssim"].mean()), "mae_mean": float(m["mae"].mean())}


def calibrate_blend() -> None:
    path = RUN / "configs" / "val_calibration.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if "blend_weight" in cfg:
        print("blend already selected", cfg["blend_weight"])
        return
    d1 = np.load(median_ref_path("val", "3M"), mmap_mode="r")
    t = np.load(temporal_ref_path("val", 10), mmap_mode="r")
    clean = np.load(CLEAN, mmap_mode="r")
    target = np.asarray(clean[np.asarray(SCENES["val"])])
    keys = list(range(0, FRAMES, 10))
    d0 = np.load(digital_path("val", "3M"), mmap_mode="r")
    tavg = np.load(temporal_average_path("val", 10), mmap_mode="r")
    tlegacy = np.load(temporal_legacy_path("val", 10), mmap_mode="r")
    direct = {}
    for name, arr in (("D0_original_D", d0), ("D1_median3", d1), ("T_average", tavg),
                      ("T_corrected", t), ("T_legacy_wrong_direction", tlegacy)):
        direct[name] = pooled_metrics(np.asarray(arr)[:, keys], target[:, keys])
    results = {}
    for w in BLEND_WEIGHT_GRID:
        pred = np.empty((d1.shape[0], len(keys), 240, 320), dtype=np.uint8)
        for local in range(d1.shape[0]):
            for ki, k in enumerate(keys):
                if w == 0.0:
                    pred[local, ki] = t[local, k]
                elif w == 1.0:
                    pred[local, ki] = d1[local, k]
                else:
                    pred[local, ki] = np.clip(np.rint(
                        w * d1[local, k].astype(np.float32) + (1 - w) * t[local, k].astype(np.float32)
                    ), 0, 255).astype(np.uint8)
        results[str(w)] = pooled_metrics(pred, target[:, keys])
    best = max(results, key=lambda x: (results[x]["pooled_psnr"], results[x]["ssim_mean"]))
    cfg["blend_weight"] = float(best)
    cfg["blend_weight_selection"] = {
        "split": "val", "scene_list": list(SCENES["val"]), "configuration": "3M_L10",
        "set": "K reference slots only", "metric": "pooled PSNR of R_K vs clean GT",
        "candidates": results, "selected": float(best),
        "note": "one fixed weight for all configs; no test-based selection",
        "reference_slot_direct_comparison": direct,
        "T_corrected_uses": "corrected production midpoint target-to-source displacement; legacy excluded from candidates",
    }
    write_json(path, cfg)
    print("selected blend weight", best, results[best])


def calibrate_alpha() -> None:
    """F2 fixed scalar alpha on val; same D/S/P as first round, recomputed here."""
    from robust_reference_metrics import aggregate, metrics_float
    from robust_reference_spec import ALPHA_GRID, CLEAN as CLEAN_ALL
    path = RUN / "configs" / "val_calibration.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if "alpha_fixed" in cfg:
        print("alpha already selected", cfg["alpha_fixed"]); return
    sc = np.asarray(SCENES["val"])
    target = np.asarray(np.load(CLEAN_ALL, mmap_mode="r")[sc]).reshape(-1, 240, 320)
    D = np.asarray(np.load(digital_path("val", "3M"))).reshape(-1, 240, 320).astype(np.float32) / 255.0
    S = np.asarray(np.load(sfp_eval_path("val"))).reshape(-1, 240, 320)
    P = np.asarray(np.load(praf_pred_path("val", "3M", 10, "D"))).reshape(-1, 240, 320)
    amask = np.tile(np.array([f % 10 != 0 for f in range(FRAMES)]), len(SCENES["val"])); kmask = ~amask
    results = {}
    for alpha in ALPHA_GRID:
        Y = np.empty_like(P); Y[amask] = np.clip(S[amask] + alpha * (P[amask] - S[amask]), 0, 1); Y[kmask] = D[kmask]
        m = metrics_float(Y, target); a = aggregate(m); an = aggregate(m, amask)
        results[str(alpha)] = {"complete_video_pooled_psnr": a["pooled_psnr"],
                               "complete_video_ssim": a["ssim_mean_allframes"],
                               "nonref_psnr_mean": an["psnr_mean_finite"], "nonref_ssim": an["ssim_mean_allframes"]}
    best = max(results, key=lambda x: (results[x]["complete_video_pooled_psnr"], results[x]["complete_video_ssim"]))
    cfg["alpha_fixed"] = float(best)
    cfg["alpha_fixed_selection"] = {"split": "val", "configuration": "3M_L10", "grid": list(ALPHA_GRID),
                                    "metric": "complete-video pooled PSNR (K=D measured)",
                                    "candidates": results, "selected": float(best)}
    write_json(path, cfg)
    print("selected alpha", best)


if __name__ == "__main__":
    calibrate_blend()
    calibrate_alpha()
