r"""Assemble frozen-model test arms from float predictions with GT only in scoring."""

from __future__ import annotations

import csv
import gzip
import json
import time
from pathlib import Path

import numpy as np

from robust_reference_features import load_features
from robust_reference_gate import _predict
from robust_reference_metrics import aggregate, fuse_outputs, metrics_float, metrics_uint8
from robust_reference_spec import (
    ALPHA_GRID,
    CONDITIONS,
    CLEAN,
    FRAMES,
    HEIGHT,
    PREV_RUN,
    RUN,
    SCENES,
    TEST_CONFIGS,
    WIDTH,
    config_name,
    condition_of,
    digital_path,
    median_ref_path,
    praf_pred_path,
    restored_ref_path,
    selected_digital_path,
    sfp_eval_path,
    temporal_ref_path,
)

BASELINES = ("B0_pure_analog_raw", "B1_analog_sfp_fp32", "B2_pure_digital_D", "B3_pure_digital_D1median")
SCHEME2 = ("F0_original_PRAF", "F1_SFP_fallback", "F2_fixed_alpha0.75", "F3_dynamic_gate",
           "F_oracle_alpha_diagnostic", "F_oracle_psnr_diagnostic")
SCHEME3 = ("H0_D+PRAF(D)", "H1_D+gate(PRAF(D))", "H2_R+PRAF(D)", "H3_D+PRAF(R)",
           "H4_R+PRAF(R)", "H5_R+gate(PRAF(R))", "H6_D1+PRAF(D1)")
IDEAL = "I0_GT+PRAF(GT)"
B4_ARM = "B4_D_select_digital"
H7_ARM = "H7_B4+PRAF(B4)"
ALL_ARMS = BASELINES + (B4_ARM,) + SCHEME2 + SCHEME3 + (H7_ARM, IDEAL)


def _kA_mask(gop: int) -> tuple[np.ndarray, np.ndarray]:
    af = np.array([f % gop != 0 for f in range(FRAMES)])
    return np.tile(af, len(SCENES["test"])), np.tile(~af, len(SCENES["test"]))


def _target_test() -> np.ndarray:
    return np.asarray(np.load(CLEAN, mmap_mode="r")[np.asarray(SCENES["test"])]).reshape(-1, HEIGHT, WIDTH)


def _prev_ideal(gop: int) -> dict[str, np.ndarray]:
    rows = []
    with gzip.open(PREV_RUN / "per_frame.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            if r["ref_condition"] == "digital_3Mbps_90dB" and int(r["L"]) == gop and r["arm"] == "hybrid_ideal":
                rows.append(r)
    if len(rows) != 2700:
        raise RuntimeError(f"previous ideal rows {len(rows)}")
    rows.sort(key=lambda r: (r["scene"], int(r["frame"])))
    out = {k: np.empty(2700, dtype=np.float64) for k in ("psnr", "ssim", "mse", "mae")}
    for i, r in enumerate(rows):
        inf = int(r["psnr_infinite"]) == 1
        out["psnr"][i] = np.inf if inf else float(r["psnr"])
        out["ssim"][i] = float(r["ssim"]); out["mse"][i] = float(r["mse"]); out["mae"][i] = float(r["mae"])
    return out


def _prev_baseline(arm_old: str, source: str = "per_frame.csv.gz") -> dict[str, np.ndarray]:
    rows = []
    path = PREV_RUN / source
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            if r["arm"] == arm_old and r.get("ref_condition", "digital_3Mbps_90dB") == "digital_3Mbps_90dB" \
                    and int(r.get("L", 10)) == 10:
                rows.append(r)
    if len(rows) != 2700:
        raise RuntimeError(f"previous baseline {arm_old}: {len(rows)}")
    rows.sort(key=lambda r: (r["scene"], int(r["frame"])))
    out = {k: np.empty(2700, dtype=np.float64) for k in ("psnr", "ssim", "mse", "mae")}
    for i, r in enumerate(rows):
        inf = int(r.get("psnr_infinite", 0)) == 1 or r.get("psnr", "") in ("", "None")
        out["psnr"][i] = np.inf if inf else float(r["psnr"])
        out["ssim"][i] = float(r["ssim"]); out["mse"][i] = float(r["mse"]); out["mae"][i] = float(r["mae"])
    return out


def _gate_alpha(split: str, key: str, gop: int, variant: str, n_frames_total: int) -> np.ndarray:
    cfg = json.loads((RUN / "configs" / f"gate_{variant}.json").read_text(encoding="utf-8"))
    X, names, scenes, frames = load_features(split, key, gop, variant)
    idx = cfg["feature_indices"]
    alpha = _predict(cfg, X[:, idx])
    a_mask, _ = _kA_mask(gop)
    out = np.zeros(n_frames_total, dtype=np.float32)
    out[a_mask] = alpha
    if len(out) != n_frames_total:
        raise RuntimeError("gate alpha length")
    return out


def _oracle_alpha(S: np.ndarray, P: np.ndarray, G: np.ndarray, mask: np.ndarray, batch: int = 64) -> np.ndarray:
    alpha = np.zeros(len(S), dtype=np.float32)
    idx = np.flatnonzero(mask)
    for start in range(0, len(idx), batch):
        ii = idx[start:start + batch]
        d = P[ii] - S[ii]
        num = np.sum((G[ii] - S[ii]) * d, axis=(1, 2))
        den = np.sum(d * d, axis=(1, 2))
        alpha[ii] = np.where(den > 1e-12, np.clip(num / np.maximum(den, 1e-12), 0, 1), 0.0)
    return alpha


def _write_rows(handle, writer, cfg, arm, stage, metrics, alpha=None) -> None:
    key, gop = cfg
    cond = condition_of(key)
    for i in range(2700):
        scene = SCENES["test"][i // FRAMES]
        frame = i % FRAMES
        is_ref = int(frame % gop == 0)
        inf = not np.isfinite(metrics["psnr"][i])
        psnr = float(metrics["psnr"][i])
        ssim = float(metrics["ssim"][i])
        q25 = int((not inf and psnr >= 25 and ssim >= 0.90) or (inf and ssim >= 0.90))
        q30 = int((not inf and psnr >= 30 and ssim >= 0.95) or (inf and ssim >= 0.95))
        a = "" if alpha is None else f"{float(alpha[i]):.8f}"
        writer.writerow({
            "ref_condition": cond.condition, "cfg": config_name(key, gop), "key": key,
            "rate_mbps": cond.rate_mbps, "attenuation_db": cond.attenuation_db,
            "analog_condition": "att_r300_a090", "analog_rate_ksps": 300, "analog_atten_db": 90,
            "L": gop, "scene": f"{scene:03d}", "frame": frame, "is_reference": is_ref,
            "frame_set": "reference" if is_ref else "nonreference",
            "stage": stage, "arm": arm, "alpha": a,
            "psnr": "" if inf else f"{psnr:.6f}", "psnr_infinite": int(inf),
            "ssim": f"{ssim:.6f}", "mse": f"{float(metrics['mse'][i]):.12f}",
            "mae_gray8": f"{float(metrics['mae'][i]):.6f}", "q25": q25, "q30": q30,
        })


def build_per_frame() -> Path:
    out = RUN / "per_frame.csv.gz"
    RUN.mkdir(parents=True, exist_ok=True)
    S = np.load(sfp_eval_path("test"), mmap_mode="r")
    target = _target_test()
    print("baseline metrics: B1 new SFP FP32", flush=True)
    m_b1 = metrics_float(np.asarray(S).reshape(-1, HEIGHT, WIDTH), target)
    m_b0 = _prev_baseline("pure_analog")
    ideal_cache = {}
    fields = ["ref_condition", "cfg", "key", "rate_mbps", "attenuation_db", "analog_condition",
              "analog_rate_ksps", "analog_atten_db", "L", "scene", "frame", "is_reference", "frame_set",
              "stage", "arm", "alpha", "psnr", "psnr_infinite", "ssim", "mse", "mae_gray8", "q25", "q30"]
    with gzip.open(out, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for cfg in TEST_CONFIGS:
            key, gop = cfg
            started = time.perf_counter()
            a_mask, k_mask = _kA_mask(gop)
            D = np.load(digital_path("test", key), mmap_mode="r")
            D1 = np.load(median_ref_path("test", key), mmap_mode="r")
            R = np.load(restored_ref_path("test", key, gop), mmap_mode="r")
            T = np.load(temporal_ref_path("test", gop), mmap_mode="r")
            P_D_raw = np.load(praf_pred_path("test", key, gop, "D"), mmap_mode="r")
            P_1_raw = np.load(praf_pred_path("test", key, gop, "D1"), mmap_mode="r")
            P_R_raw = np.load(praf_pred_path("test", key, gop, "R"), mmap_mode="r")
            Q = np.load(selected_digital_path("test", key), mmap_mode="r")
            P_B4_raw = np.load(praf_pred_path("test", key, gop, "B4"), mmap_mode="r")
            if not np.array_equal(np.asarray(R)[:, 0::gop], np.asarray(D1)[:, 0::gop]):
                raise RuntimeError("R_K differs from selected D1_K")
            # PRAF(R) runs through the separately built R-key cache. At selected
            # w=1 its inputs equal D1; retain both and require exact equality.
            if not np.array_equal(np.asarray(P_R_raw), np.asarray(P_1_raw)):
                raise RuntimeError("PRAF(R) and PRAF(D1) predictions differ at selected w=1")
            Df = np.asarray(D, dtype=np.float32).reshape(-1, HEIGHT, WIDTH) / 255.0
            D1f = np.asarray(D1, dtype=np.float32).reshape(-1, HEIGHT, WIDTH) / 255.0
            Rf = np.asarray(R, dtype=np.float32).reshape(-1, HEIGHT, WIDTH) / 255.0
            Qf = np.asarray(Q, dtype=np.float32).reshape(-1, HEIGHT, WIDTH) / 255.0
            P_D = np.asarray(P_D_raw).reshape(-1, HEIGHT, WIDTH)
            P_1 = np.asarray(P_1_raw).reshape(-1, HEIGHT, WIDTH)
            P_R = np.asarray(P_R_raw).reshape(-1, HEIGHT, WIDTH)
            P_B4 = np.asarray(P_B4_raw).reshape(-1, HEIGHT, WIDTH)
            Sf = np.asarray(S, dtype=np.float32).reshape(-1, HEIGHT, WIDTH)
            Gf = target.astype(np.float32) / 255.0
            alpha_D = _gate_alpha("test", key, gop, "D", 2700)
            alpha_1 = _gate_alpha("test", key, gop, "D1", 2700)
            alpha_oracle = _oracle_alpha(Sf, P_D, Gf, a_mask)
            fixed = float(json.loads((RUN / "configs" / "val_calibration.json").read_text())["alpha_fixed"])

            def compose(Ksrc: np.ndarray, Asrc: np.ndarray) -> np.ndarray:
                y = np.empty((2700, HEIGHT, WIDTH), dtype=np.float32)
                y[k_mask] = Ksrc[k_mask]
                y[a_mask] = Asrc[a_mask]
                return y

            def interp(P: np.ndarray, alpha: np.ndarray) -> np.ndarray:
                return compose(Df, fuse_outputs(Sf, P, alpha))

            outputs = {}
            # baseline metrics
            m_b2 = metrics_float(Df, target); m_b3 = metrics_float(D1f, target)
            outputs["B2_pure_digital_D"] = ("baseline", m_b2, None)
            outputs["B3_pure_digital_D1median"] = ("baseline", m_b3, None)
            outputs[B4_ARM] = ("baseline", metrics_float(Qf, target), None)
            # scheme 2
            m_h0 = metrics_float(compose(Df, P_D), target)
            outputs["H0_D+PRAF(D)"] = ("scheme3", m_h0, None)
            outputs["F0_original_PRAF"] = ("scheme2", m_h0, np.where(a_mask, 1.0, np.nan))
            m_f1 = metrics_float(compose(Df, Sf), target)
            outputs["F1_SFP_fallback"] = ("scheme2", m_f1, np.where(a_mask, 0.0, np.nan))
            m_f2 = metrics_float(interp(P_D, np.full(2700, fixed, dtype=np.float32)), target)
            outputs["F2_fixed_alpha0.75"] = ("scheme2", m_f2, np.where(a_mask, fixed, np.nan))
            m_f3 = metrics_float(interp(P_D, alpha_D), target)
            outputs["F3_dynamic_gate"] = ("scheme2", m_f3, np.where(a_mask, alpha_D, np.nan))
            outputs["H1_D+gate(PRAF(D))"] = ("scheme3", m_f3, np.where(a_mask, alpha_D, np.nan))
            m_foa = metrics_float(interp(P_D, alpha_oracle), target)
            outputs["F_oracle_alpha_diagnostic"] = ("scheme2_diagnostic", m_foa, np.where(a_mask, alpha_oracle, np.nan))
            # PSNR-oracle: choose whole output per frame with lower MSE (diagnostic only).
            mse_s = np.mean((Sf - Gf) ** 2, axis=(1, 2)); mse_p = np.mean((P_D - Gf) ** 2, axis=(1, 2))
            choose_p = mse_p < mse_s
            P_oracle = np.where(choose_p[:, None, None], P_D, Sf)
            m_fop = metrics_float(compose(Df, P_oracle), target)
            outputs["F_oracle_psnr_diagnostic"] = ("scheme2_diagnostic", m_fop,
                                                   np.where(a_mask, choose_p.astype(np.float32), np.nan))
            # scheme 3
            outputs["H2_R+PRAF(D)"] = ("scheme3", metrics_float(compose(Rf, P_D), target), None)
            outputs["H3_D+PRAF(R)"] = ("scheme3", metrics_float(compose(Df, P_R), target), None)
            m_h4 = metrics_float(compose(Rf, P_R), target)
            outputs["H4_R+PRAF(R)"] = ("scheme3", m_h4, None)
            # Here K must be R, not D (interp used D at K); rebuild with R K.
            y_h5 = compose(Rf, fuse_outputs(Sf, P_R, alpha_1))
            m_h5 = metrics_float(y_h5, target)
            outputs["H5_R+gate(PRAF(R))"] = ("scheme3", m_h5, np.where(a_mask, alpha_1, np.nan))
            outputs["H6_D1+PRAF(D1)"] = ("scheme3", m_h4, None)
            outputs[H7_ARM] = ("fair_hybrid_digital_selector", metrics_float(compose(Qf, P_B4), target), None)
            # emit per arm
            for arm in ALL_ARMS:
                if arm == "B0_pure_analog_raw":
                    stage, m, alpha = "baseline", m_b0, None
                elif arm == "B1_analog_sfp_fp32":
                    stage, m, alpha = "baseline", m_b1, None
                elif arm == IDEAL:
                    if gop not in ideal_cache:
                        ideal_cache[gop] = _prev_ideal(gop)
                    stage, m, alpha = "ideal", ideal_cache[gop], None
                else:
                    stage, m, alpha = outputs[arm]
                _write_rows(handle, writer, cfg, arm, stage, m, alpha)
            print(f"assembled {key} L{gop}: {len(ALL_ARMS)} arms, {time.perf_counter()-started:.1f}s", flush=True)
    return out


if __name__ == "__main__":
    build_per_frame()
