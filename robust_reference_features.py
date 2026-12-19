r"""Receiver-visible frame features for the F3 reliability gate.

No GT, no other-modality pixels, no XOR-derived error rate and no test labels
are used here.  Every feature is computed from the legal K receiver frames and
the frozen model's A-side inference outputs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from robust_reference_data import receiver_fields
from robust_reference_spec import (
    CONDITIONS,
    FRAMES,
    RAW_ANALOG,
    SCENES,
    SFP_META_GOP,
    condition_of,
    digital_path,
    key_indices,
    median_ref_path,
    praf_pred_path,
    schedule,
    sfp_eval_path,
    temporal_ref_path,
)

FEATURE_NAMES = [
    "fc_prev", "fc_next", "fc_mean", "fc_min", "fc_absdiff",
    "sync_false_prev", "sync_false_next", "sync_false_sum",
    "predicted_rows_prev", "predicted_rows_next", "predicted_rows_sum",
    "row_corr_mean_min", "row_corr_std_max", "row_corr_min", "clock_abs_ppm_mean",
    "row_half_distance_mean", "filled_rows_min", "filled_pixels_min",
    "d_impulse_mae_prev", "d_impulse_mae_next", "d_impulse_mae_mean",
    "d_t_residual_mae_prev", "d_t_residual_mae_next", "d_t_residual_mae_mean",
    "d_std_mean", "t_std_mean",
    "raw_sfp_mae", "raw_mean", "noisy_std", "sfp_std",
    "p_s_mae", "p_s_rms", "p_s_p95", "p_s_std",
    "p_mean", "s_mean", "p_std", "p_grad_abs", "s_grad_abs", "p_s_grad_absdiff",
    "dist_prev_norm", "dist_next_norm", "next_valid",
]


def feature_path(split: str, key: str, gop: int, variant: str) -> Path:
    return praf_pred_path(split, key, gop, variant).with_name(f"gate_features_{variant}.npz")


def extract(split: str, key: str, gop: int, variant: str) -> Path:
    out = feature_path(split, key, gop, variant)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print("skip features", out)
        return out
    cond = condition_of(key)
    n = len(SCENES[split])
    digital = np.load(digital_path(split, key), mmap_mode="r")
    d1 = np.load(median_ref_path(split, key), mmap_mode="r")
    temporal = np.load(temporal_ref_path(split, gop), mmap_mode="r")
    praf = np.load(praf_pred_path(split, key, gop, variant), mmap_mode="r")
    sfp = np.load(sfp_eval_path(split), mmap_mode="r")
    noisy_all = np.load("data/multi_channel_cache/noisy_att_r300_a090.npy", mmap_mode="r")
    feats = {name: [] for name in FEATURE_NAMES}
    ids_scene, ids_frame = [], []
    for local, scene in enumerate(SCENES[split]):
        for frame in range(FRAMES):
            if schedule(frame, gop) != "A":
                continue
            prev_key, next_key, next_valid = key_indices(frame, gop)
            fields_p = receiver_fields(key, scene, prev_key)
            fields_n = receiver_fields(key, scene, next_key)
            ids_scene.append(scene)
            ids_frame.append(frame)
            f = feats
            fp, fn = fields_p, fields_n
            f["fc_prev"].append(fp["frame_correlation"]); f["fc_next"].append(fn["frame_correlation"])
            f["fc_mean"].append((fp["frame_correlation"] + fn["frame_correlation"]) / 2)
            f["fc_min"].append(min(fp["frame_correlation"], fn["frame_correlation"]))
            f["fc_absdiff"].append(abs(fp["frame_correlation"] - fn["frame_correlation"]))
            for label, fld in (("prev", fp), ("next", fn)):
                f[f"sync_false_{label}"].append(fld["row_sync_false_n"])
                f[f"predicted_rows_{label}"].append(fld["predicted_rows_n"])
                f[f"d_impulse_mae_{label}"].append(float(np.mean(np.abs(
                    np.asarray(digital[local, prev_key if label == "prev" else next_key], dtype=np.float32) -
                    np.asarray(d1[local, prev_key if label == "prev" else next_key], dtype=np.float32)))) / 255.0)
                f[f"d_t_residual_mae_{label}"].append(float(np.mean(np.abs(
                    np.asarray(digital[local, prev_key if label == "prev" else next_key], dtype=np.float32) -
                    np.asarray(temporal[local, prev_key if label == "prev" else next_key], dtype=np.float32)))) / 255.0)
            f["sync_false_sum"].append(fp["row_sync_false_n"] + fn["row_sync_false_n"])
            f["predicted_rows_sum"].append(fp["predicted_rows_n"] + fn["predicted_rows_n"])
            f["row_corr_mean_min"].append(min(fp["row_corr_mean"], fn["row_corr_mean"]))
            f["row_corr_std_max"].append(max(fp["row_corr_std"], fn["row_corr_std"]))
            f["row_corr_min"].append(min(fp["row_corr_min"], fn["row_corr_min"]))
            f["clock_abs_ppm_mean"].append((abs(fp["clock_error_ppm"]) + abs(fn["clock_error_ppm"])) / 2)
            f["row_half_distance_mean"].append((fp["row_half_distance_mean"] + fn["row_half_distance_mean"]) / 2)
            f["filled_rows_min"].append(min(fp["filled_rows"], fn["filled_rows"]))
            f["filled_pixels_min"].append(min(fp["filled_pixels"], fn["filled_pixels"]))
            f["d_impulse_mae_mean"].append((f["d_impulse_mae_prev"][-1] + f["d_impulse_mae_next"][-1]) / 2)
            f["d_t_residual_mae_mean"].append((f["d_t_residual_mae_prev"][-1] + f["d_t_residual_mae_next"][-1]) / 2)
            dp = np.asarray(digital[local, prev_key], dtype=np.float32) / 255.0
            dn = np.asarray(digital[local, next_key], dtype=np.float32) / 255.0
            tp = np.asarray(temporal[local, prev_key], dtype=np.float32) / 255.0
            tn = np.asarray(temporal[local, next_key], dtype=np.float32) / 255.0
            f["d_std_mean"].append(float((dp.std() + dn.std()) / 2))
            f["t_std_mean"].append(float((tp.std() + tn.std()) / 2))
            raw = np.asarray(noisy_all[scene, frame], dtype=np.float32) / 255.0
            s = np.asarray(sfp[local, frame], dtype=np.float32)
            p = np.asarray(praf[local, frame], dtype=np.float32)
            diff = p - s
            f["raw_sfp_mae"].append(float(np.mean(np.abs(s - raw))))
            f["raw_mean"].append(float(raw.mean())); f["noisy_std"].append(float(raw.std()))
            f["sfp_std"].append(float(s.std()))
            f["p_s_mae"].append(float(np.mean(np.abs(diff))))
            f["p_s_rms"].append(float(np.sqrt(np.mean(diff * diff))))
            f["p_s_p95"].append(float(np.percentile(np.abs(diff), 95)))
            f["p_s_std"].append(float(diff.std()))
            f["p_mean"].append(float(p.mean())); f["s_mean"].append(float(s.mean()))
            f["p_std"].append(float(p.std()))
            pg = np.abs(np.diff(p, axis=0)).mean() + np.abs(np.diff(p, axis=1)).mean()
            sg = np.abs(np.diff(s, axis=0)).mean() + np.abs(np.diff(s, axis=1)).mean()
            f["p_grad_abs"].append(float(pg)); f["s_grad_abs"].append(float(sg))
            f["p_s_grad_absdiff"].append(float(abs(pg - sg)))
            f["dist_prev_norm"].append((frame - prev_key) / gop)
            f["dist_next_norm"].append((next_key - frame) / gop)
            f["next_valid"].append(next_valid)
    arrays = {name: np.asarray(feats[name], dtype=np.float32) for name in FEATURE_NAMES}
    np.savez_compressed(out, scene=np.asarray(ids_scene, dtype=np.int16),
                        frame=np.asarray(ids_frame, dtype=np.int16),
                        **arrays)
    print("features", out, len(ids_frame), flush=True)
    return out


def load_features(split: str, key: str, gop: int, variant: str) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    z = np.load(feature_path(split, key, gop, variant), allow_pickle=False)
    names = [n for n in FEATURE_NAMES if n in z.files]
    x = np.stack([z[n] for n in names], axis=1).astype(np.float64)
    return x, names, z["scene"], z["frame"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--configs", nargs="+", default=["3M_L10"])
    parser.add_argument("--variants", nargs="+", default=["D", "D1"])
    args = parser.parse_args()
    for split in args.splits:
        for cfg in args.configs:
            key, ltxt = cfg.split("_L")
            for variant in args.variants:
                extract(split, key, int(ltxt), variant)
