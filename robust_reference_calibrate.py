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
    digital_path,
    median_ref_path,
    temporal_ref_path,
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
    }
    write_json(path, cfg)
    print("selected blend weight", best, results[best])


if __name__ == "__main__":
    calibrate_blend()
