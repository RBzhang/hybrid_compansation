r"""Aggregate tables and scene-cluster paired bootstrap for robust-reference arms."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from robust_reference_metrics import aggregate, metrics_uint8
from robust_reference_spec import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    CONDITIONS,
    CLEAN,
    RUN,
    SCENES,
    TEST_CONFIGS,
    config_name,
    condition_of,
    temporal_average_path,
    temporal_legacy_path,
    temporal_ref_path,
)

SETS = ("all", "reference", "nonreference", "common_targets")
CONTRASTS = [
    ("H1-H0", "H1_D+gate(PRAF(D))", "H0_D+PRAF(D)"),
    ("H2-H0", "H2_R+PRAF(D)", "H0_D+PRAF(D)"),
    ("H3-H0", "H3_D+PRAF(R)", "H0_D+PRAF(D)"),
    ("H4-H0", "H4_R+PRAF(R)", "H0_D+PRAF(D)"),
    ("H5-H4", "H5_R+gate(PRAF(R))", "H4_R+PRAF(R)"),
    ("H5-H0", "H5_R+gate(PRAF(R))", "H0_D+PRAF(D)"),
    ("H4-H3", "H4_R+PRAF(R)", "H3_D+PRAF(R)"),
    ("H4-H2", "H4_R+PRAF(R)", "H2_R+PRAF(D)"),
    ("H6-H0", "H6_D1+PRAF(D1)", "H0_D+PRAF(D)"),
    ("H4-H6", "H4_R+PRAF(R)", "H6_D1+PRAF(D1)"),
    ("B3-H4", "B3_pure_digital_D1median", "H4_R+PRAF(R)"),
    ("B3-H5", "B3_pure_digital_D1median", "H5_R+gate(PRAF(R))"),
    ("B3-B2", "B3_pure_digital_D1median", "B2_pure_digital_D"),
    ("H0-B1", "H0_D+PRAF(D)", "B1_analog_sfp_fp32"),
    ("H0-B2", "H0_D+PRAF(D)", "B2_pure_digital_D"),
    ("H4-B1", "H4_R+PRAF(R)", "B1_analog_sfp_fp32"),
    ("H4-B2", "H4_R+PRAF(R)", "B2_pure_digital_D"),
    ("H4-B3", "H4_R+PRAF(R)", "B3_pure_digital_D1median"),
    ("H5-B1", "H5_R+gate(PRAF(R))", "B1_analog_sfp_fp32"),
    ("B1-B0", "B1_analog_sfp_fp32", "B0_pure_analog_raw"),
    ("F1-F0", "F1_SFP_fallback", "F0_original_PRAF"),
    ("F2-F1", "F2_fixed_alpha0.75", "F1_SFP_fallback"),
    ("F2-F0", "F2_fixed_alpha0.75", "F0_original_PRAF"),
    ("F3-F1", "F3_dynamic_gate", "F1_SFP_fallback"),
    ("F3-F0", "F3_dynamic_gate", "F0_original_PRAF"),
    ("F3-F2", "F3_dynamic_gate", "F2_fixed_alpha0.75"),
    ("F_oracle_alpha-F1", "F_oracle_alpha_diagnostic", "F1_SFP_fallback"),
    ("F_oracle_alpha-F0", "F_oracle_alpha_diagnostic", "F0_original_PRAF"),
    ("F_oracle_psnr-F1", "F_oracle_psnr_diagnostic", "F1_SFP_fallback"),
    ("F_oracle_psnr-F0", "F_oracle_psnr_diagnostic", "F0_original_PRAF"),
    ("I0-H0", "I0_GT+PRAF(GT)", "H0_D+PRAF(D)"),
    ("I0-H4", "I0_GT+PRAF(GT)", "H4_R+PRAF(R)"),
    ("B4-B2", "B4_D_select_digital", "B2_pure_digital_D"),
    ("B4-B3", "B4_D_select_digital", "B3_pure_digital_D1median"),
    ("H7-H6", "H7_B4+PRAF(B4)", "H6_D1+PRAF(D1)"),
    ("H7-B4", "H7_B4+PRAF(B4)", "B4_D_select_digital"),
    ("H7-B1", "H7_B4+PRAF(B4)", "B1_analog_sfp_fp32"),
    ("H7-H0", "H7_B4+PRAF(B4)", "H0_D+PRAF(D)"),
    ("H7-H4", "H7_B4+PRAF(B4)", "H4_R+PRAF(R)"),
]


def read_per_frame() -> dict:
    data = defaultdict(lambda: {k: np.empty(2700, dtype=np.float64) for k in
                                ("psnr", "ssim", "mse", "mae", "alpha")})
    meta = {}
    with gzip.open(RUN / "per_frame.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            cfg = r["cfg"]; arm = r["arm"]
            if (cfg, arm) not in meta:
                meta[(cfg, arm)] = {k: r[k] for k in ("stage", "key", "rate_mbps", "attenuation_db", "L")}
            local = (int(r["scene"]) - 243) * 100 + int(r["frame"])
            d = data[(cfg, arm)]
            d["psnr"][local] = np.inf if int(r["psnr_infinite"]) else float(r["psnr"])
            d["ssim"][local] = float(r["ssim"]); d["mse"][local] = float(r["mse"])
            d["mae"][local] = float(r["mae_gray8"])
            d["alpha"][local] = float("nan") if r["alpha"] in ("", "nan") else float(r["alpha"])
    return {"data": dict(data), "meta": meta}


def _idx_for(cfg: str, set_name: str) -> np.ndarray:
    l = int(cfg.split("_L")[1])
    af = np.array([f % l != 0 for f in range(100)])
    kf = ~af
    common = np.array([f % 5 != 0 for f in range(100)])
    pattern = {"all": np.ones(100, dtype=bool), "reference": kf, "nonreference": af,
               "common_targets": common}[set_name]
    return np.tile(pattern, 27)


def _stats_row(tab: dict, cfg: str, arm: str, set_name: str, idx: np.ndarray) -> dict:
    md = tab["meta"][(cfg, arm)]
    m = tab["data"][(cfg, arm)]
    sub = {k: v[idx] for k, v in m.items() if k != "alpha"}
    a = aggregate(sub)
    return {"cfg": cfg, "key": md["key"], "rate_mbps": md["rate_mbps"],
            "attenuation_db": md["attenuation_db"], "L": int(md["L"]),
            "analog_condition": "att_r300_a090", "arm": arm, "stage": md["stage"],
            "set": set_name, **a}


def write_aggregates(tab: dict) -> None:
    full_rows, ref_rows, non_rows, common_rows, scene_rows = [], [], [], [], []
    for cfg in [config_name(k, l) for k, l in TEST_CONFIGS]:
        arms = sorted(a for (c, a) in tab["meta"] if c == cfg)
        for arm in arms:
            for set_name in SETS:
                idx = _idx_for(cfg, set_name)
                row = _stats_row(tab, cfg, arm, set_name, idx)
                {"all": full_rows, "reference": ref_rows, "nonreference": non_rows,
                 "common_targets": common_rows}[set_name].append(row)
            for local in range(27):
                for set_name in ("all", "reference", "nonreference"):
                    idx = _idx_for(cfg, set_name).reshape(27, 100)[local]
                    m = tab["data"][(cfg, arm)]
                    sub = {k: v.reshape(27, 100)[local][idx] for k, v in m.items() if k != "alpha"}
                    agg = aggregate(sub)
                    scene_rows.append({"cfg": cfg, "L": int(cfg.split("_L")[1]),
                                       "arm": arm, "scene": f"{SCENES['test'][local]:03d}",
                                       "set": set_name, **agg})
    for name, rows in (("full_video.csv", full_rows), ("per_condition.csv", full_rows),
                       ("reference_only.csv", ref_rows), ("nonreference_only.csv", non_rows),
                       ("common_targets.csv", common_rows), ("per_scene.csv", scene_rows)):
        with (RUN / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("wrote", name, len(rows), flush=True)


def _bootstrap_weights() -> np.ndarray:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = np.zeros((BOOTSTRAP_DRAWS, 27), dtype=np.float64)
    for b in range(BOOTSTRAP_DRAWS):
        weights[b] = np.bincount(rng.integers(0, 27, size=27), minlength=27)
    return weights


def write_paired(tab: dict) -> None:
    W = _bootstrap_weights()
    rows = []
    for cfg in [config_name(k, l) for k, l in TEST_CONFIGS]:
        key, l = cfg.split("_L"); cond = condition_of(key)
        arms = set(a for c, a in tab["meta"] if c == cfg)
        for set_name in SETS:
            idx = _idx_for(cfg, set_name)
            n_frames = int(np.count_nonzero(idx))
            for contrast, aa, bb in CONTRASTS:
                if aa not in arms or bb not in arms:
                    continue
                a, b = tab["data"][(cfg, aa)], tab["data"][(cfg, bb)]
                mse_a = a["mse"][idx].reshape(27, -1); mse_b = b["mse"][idx].reshape(27, -1)
                sums_a, sums_b = mse_a.sum(1), mse_b.sum(1)
                ca = np.full(27, mse_a.shape[1], dtype=np.float64); cb = ca.copy()
                # A set containing only lossless frames has MSE=0 and PSNR=+inf.
                # Report its finite-value fields as null/blank; never substitute
                # 100 dB or subtract inf from inf in a bootstrap draw.
                ma = (W @ sums_a) / (W @ ca); mb = (W @ sums_b) / (W @ cb)
                finite_a_pool = bool(sums_a.sum() > 0 and np.all(ma > 0))
                finite_b_pool = bool(sums_b.sum() > 0 and np.all(mb > 0))
                psa = -10 * np.log10(ma) if finite_a_pool else None
                psb = -10 * np.log10(mb) if finite_b_pool else None
                est_a = -10 * np.log10(sums_a.sum() / n_frames) if sums_a.sum() > 0 else None
                est_b = -10 * np.log10(sums_b.sum() / n_frames) if sums_b.sum() > 0 else None
                boot = psa - psb if finite_a_pool and finite_b_pool else None
                sa = a["ssim"][idx].reshape(27, -1).sum(1); sb = b["ssim"][idx].reshape(27, -1).sum(1)
                ssa = (W @ sa) / (W @ ca); ssb = (W @ sb) / (W @ cb)
                ssd_boot = ssa - ssb
                # Per-frame PSNR comparisons on the same identities; infinities only from GT.
                pa = a["psnr"][idx]; pb = b["psnr"][idx]
                scene_ps_a = np.array([-10 * np.log10(mse_a[i].mean()) if mse_a[i].mean() > 0 else np.inf for i in range(27)])
                scene_ps_b = np.array([-10 * np.log10(mse_b[i].mean()) if mse_b[i].mean() > 0 else np.inf for i in range(27)])
                finite_common = np.isfinite(pa) & np.isfinite(pb)
                d_ps = pa[finite_common] - pb[finite_common]
                if finite_common.any():
                    # Mean finite-PSNR difference: per-scene sums/counts on the
                    # common finite identities, with infinities never averaged.
                    sums_d = np.zeros(27, dtype=np.float64); counts_d = np.zeros(27, dtype=np.float64)
                    smask = idx.reshape(27, 100)
                    for s in range(27):
                        psa_s = a["psnr"].reshape(27, 100)[s][smask[s]]
                        psb_s = b["psnr"].reshape(27, 100)[s][smask[s]]
                        fc = np.isfinite(psa_s) & np.isfinite(psb_s)
                        sums_d[s] = float((psa_s[fc] - psb_s[fc]).sum()); counts_d[s] = float(fc.sum())
                    mean_diff = float(d_ps.mean())
                    if counts_d.sum() > 0:
                        den = W @ counts_d
                        bd = np.divide(W @ sums_d, den, out=np.zeros_like(den), where=den > 0)
                        lo, hi = np.percentile(bd[den > 0], [2.5, 97.5])
                    else:
                        lo = hi = None
                else:
                    mean_diff = lo = hi = None
                # IEEE comparisons support the legitimate +inf PSNR of I0 GT
                # slots: +inf > finite is a strict win, +inf == +inf is a tie.
                # Report all-sample, tie and non-tie denominators explicitly.
                win = pa > pb; loss = pa < pb; tie = pa == pb
                nontie = win | loss
                mse_cmp = a["mse"][idx] - b["mse"][idx]
                rows.append({
                    "cfg": cfg, "key": key, "rate_mbps": cond.rate_mbps, "attenuation_db": cond.attenuation_db,
                    "L": int(l), "contrast": contrast, "arm_a": aa, "arm_b": bb, "set": set_name,
                    "n_frames": n_frames, "n_scenes": 27,
                    "pooled_psnr_a": "" if est_a is None else float(est_a),
                    "pooled_psnr_b": "" if est_b is None else float(est_b),
                    "pooled_psnr_diff": "" if est_a is None or est_b is None else float(est_a - est_b),
                    "pooled_psnr_ci_low": "" if boot is None else float(np.percentile(boot, 2.5)),
                    "pooled_psnr_ci_high": "" if boot is None else float(np.percentile(boot, 97.5)),
                    "scene_pooled_win_rate": float(np.mean(scene_ps_a > scene_ps_b)),
                    "scene_pooled_tie_rate": float(np.mean(scene_ps_a == scene_ps_b)),
                    "frame_psnr_win_rate_all": float(win.sum() / n_frames),
                    "frame_psnr_win_rate": float(win.sum() / nontie.sum()) if nontie.any() else "",
                    "frame_psnr_tie_rate": float(tie.sum() / n_frames),
                    "frame_psnr_loss_rate_all": float(loss.sum() / n_frames),
                    "frame_mse_win_rate": float(np.sum(mse_cmp < 0) / n_frames),
                    "frame_mse_tie_rate": float(np.sum(mse_cmp == 0) / n_frames),
                    "n_frame_finite_common": int(finite_common.sum()),
                    "mean_psnr_finite_diff": "" if mean_diff is None else mean_diff,
                    "mean_psnr_finite_ci_low": "" if lo is None else float(lo),
                    "mean_psnr_finite_ci_high": "" if hi is None else float(hi),
                    "ssim_diff": float(a["ssim"][idx].mean() - b["ssim"][idx].mean()),
                    "ssim_ci_low": float(np.percentile(ssd_boot, 2.5)),
                    "ssim_ci_high": float(np.percentile(ssd_boot, 97.5)),
                    "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
                })
    with (RUN / "paired_ci.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print("wrote paired_ci.csv", len(rows), flush=True)


def write_gate_diagnostics(tab: dict) -> None:
    rows = []
    for cfg in [config_name(k, l) for k, l in TEST_CONFIGS]:
        idx = _idx_for(cfg, "nonreference")
        n = int(np.count_nonzero(idx))
        sfp = tab["data"][(cfg, "B1_analog_sfp_fp32")]["mse"][idx]
        entries = (("H0_D+PRAF(D)", "H0_D+PRAF(D)", False),
                   ("H1_D+gate(PRAF(D))", "H0_D+PRAF(D)", True),
                   ("H4_R+PRAF(R)", "H4_R+PRAF(R)", False),
                   ("H5_R+gate(PRAF(R))", "H4_R+PRAF(R)", True),
                   ("H7_B4+PRAF(B4)", "H7_B4+PRAF(B4)", False),
                   ("F_oracle_alpha_diagnostic", "H0_D+PRAF(D)", True))
        for arm, raw_arm, gate in entries:
            d = tab["data"][(cfg, arm)]
            mse_final = d["mse"][idx]
            mse_p = tab["data"][(cfg, raw_arm)]["mse"][idx]  # unfused PRAF(P), not Y
            psnr_gain = (-10 * np.log10(mse_final)) - (-10 * np.log10(sfp))
            alpha = d["alpha"][idx]
            if not gate:
                alpha = np.ones(n, dtype=np.float64)
            if alpha.shape != (n,) or np.isnan(alpha).any():
                raise RuntimeError(f"gate alpha missing {cfg} {arm}")
            # Post-hoc diagnostic only: compare the UNFUSED original PRAF P
            # against SFP S using GT, before any soft interpolation.
            cand_beneficial = mse_p < sfp
            cand_harmful = mse_p > sfp
            cand_tie = mse_p == sfp
            soft_reject = alpha < 0.5
            zero_reject = alpha <= 1e-12
            improved_over_p = mse_final < mse_p
            worse_than_p = mse_final > mse_p
            among_harmful_improved = float(np.mean(improved_over_p[cand_harmful])) if cand_harmful.any() else float("nan")
            among_harmful_to_sfp_or_better = float(np.mean(mse_final[cand_harmful] <= sfp[cand_harmful])) if cand_harmful.any() else float("nan")
            row = {"cfg": cfg, "arm": arm, "gate_is_learned_or_oracle": int(gate),
                   "unfused_P_arm": raw_arm, "n_nonref": n,
                   "alpha_mean": float(alpha.mean()), "alpha_std": float(alpha.std()),
                   "alpha_min": float(alpha.min()), "alpha_max": float(alpha.max()),
                   "alpha_p05": float(np.percentile(alpha, 5)), "alpha_p25": float(np.percentile(alpha, 25)),
                   "alpha_p50": float(np.percentile(alpha, 50)), "alpha_p75": float(np.percentile(alpha, 75)),
                   "alpha_p95": float(np.percentile(alpha, 95)),
                   "alpha_below_0.5_rate": float(np.mean(alpha < 0.5)),
                   "alpha_zero_rate": float(np.mean(alpha <= 1e-12)),
                   "alpha_one_rate": float(np.mean(alpha >= 1 - 1e-12)),
                   # Final Y vs SFP (deployment result).
                   "negative_gain_frame_rate_vs_SFP": float(np.mean(mse_final > sfp)),
                   "beneficial_frame_rate_vs_SFP": float(np.mean(mse_final < sfp)),
                   "tie_frame_rate_vs_SFP": float(np.mean(mse_final == sfp)),
                   # UNFUSED P vs S (original candidate reliability).
                   "unfused_P_beneficial_vs_SFP_rate": float(np.mean(cand_beneficial)),
                   "unfused_P_harmful_vs_SFP_rate": float(np.mean(cand_harmful)),
                   "unfused_P_tie_vs_SFP_rate": float(np.mean(cand_tie)),
                   "unfused_P_count_beneficial": int(cand_beneficial.sum()),
                   "unfused_P_count_harmful": int(cand_harmful.sum()),
                   # Soft alpha<.5 means down-weight, NOT hard rejection; alpha=0 is full fallback.
                   "soft_downweight_beneficial_rate_among_P_benefit": float(np.sum(soft_reject & cand_beneficial) / max(cand_beneficial.sum(), 1)),
                   "full_reject_beneficial_rate_among_P_benefit": float(np.sum(zero_reject & cand_beneficial) / max(cand_beneficial.sum(), 1)),
                   "soft_downweight_harmful_rate_among_P_harmful": float(np.sum(soft_reject & cand_harmful) / max(cand_harmful.sum(), 1)),
                   "full_fallback_harmful_rate_among_P_harmful": float(np.sum(zero_reject & cand_harmful) / max(cand_harmful.sum(), 1)),
                   "final_improves_over_P_rate_among_P_harmful": among_harmful_improved,
                   "final_improves_over_P_rate_among_P_benefit": float(np.mean(improved_over_p[cand_beneficial])) if cand_beneficial.any() else float("nan"),
                   "final_worse_than_P_rate_among_P_benefit": float(np.mean(worse_than_p[cand_beneficial])) if cand_beneficial.any() else float("nan"),
                   "final_at_most_SFP_rate_among_P_harmful": among_harmful_to_sfp_or_better,
                   "net_delta_mse_SminusFinal_mean": float((sfp - mse_final).mean()),
                   "net_delta_mse_SminusP_mean": float((sfp - mse_p).mean()),
                   "gain_vs_SFP_psnr_mean": float(psnr_gain.mean()),
                   "gain_vs_SFP_psnr_q05": float(np.percentile(psnr_gain, 5)),
                   "gain_vs_SFP_psnr_q10": float(np.percentile(psnr_gain, 10)),
                   "gain_vs_SFP_psnr_q50": float(np.percentile(psnr_gain, 50)),
                   "gain_vs_SFP_psnr_min": float(psnr_gain.min()),
                   "gain_vs_SFP_psnr_max": float(psnr_gain.max())}
            rows.append(row)
    with (RUN / "gate_diagnostics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print("wrote gate_diagnostics.csv", len(rows), flush=True)


def write_restoration_ablation(tab: dict) -> None:
    target = np.asarray(np.load(CLEAN, mmap_mode="r")[np.asarray(SCENES["test"])]).reshape(-1, 240, 320)
    rows = []
    for cfg in [config_name(k, l) for k, l in TEST_CONFIGS]:
        key, l = cfg.split("_L"); l = int(l); idx = _idx_for(cfg, "reference")
        arms = {"D0_original_D": tab["data"][(cfg, "B2_pure_digital_D")],
                "D1_digital_only_median": tab["data"][(cfg, "B3_pure_digital_D1median")],
                "D3_fixed_blend_R": tab["data"][(cfg, "H4_R+PRAF(R)")]}
        for name in ("D0_original_D", "D1_digital_only_median", "D3_fixed_blend_R"):
            d = arms[name]
            a = aggregate({k: d[k][idx] for k in ("psnr", "ssim", "mse", "mae")})
            rows.append({"cfg": cfg, "L": l, "arm": name, **a})
        for name, path in (("D2_analog_T_average", temporal_average_path("test", l)),
                           ("D2_analog_T_corrected", temporal_ref_path("test", l)),
                           ("D2_analog_T_legacy_wrong_direction_DIAGNOSTIC", temporal_legacy_path("test", l))):
            T = np.asarray(np.load(path, mmap_mode="r")).reshape(-1, 240, 320)[idx]
            a = aggregate(metrics_uint8(T, target[idx]))
            rows.append({"cfg": cfg, "L": l, "arm": name, **a})
    with (RUN / "restoration_ablation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print("wrote restoration_ablation.csv", len(rows), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    tab = read_per_frame()
    write_aggregates(tab)
    write_paired(tab)
    write_gate_diagnostics(tab)
    write_restoration_ablation(tab)


if __name__ == "__main__":
    main()
