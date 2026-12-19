r"""Figures for the robust-reference P0 round (all labels ASCII for portability)."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from robust_reference_spec import RUN, TEST_CONFIGS, config_name

FIG = RUN / "figures"
INDEX = []
SHORT = {
    "B0_pure_analog_raw": "B0 analog raw", "B1_analog_sfp_fp32": "B1 analog SFP",
    "B2_pure_digital_D": "B2 digital D", "B3_pure_digital_D1median": "B3 digital D1",
    "H0_D+PRAF(D)": "H0 D+PRAF(D)", "H1_D+gate(PRAF(D))": "H1 D+gate(PRAF(D))",
    "H2_R+PRAF(D)": "H2 R+PRAF(D)", "H3_D+PRAF(R)": "H3 D+PRAF(R)",
    "H4_R+PRAF(R)": "H4 R+PRAF(R)", "H5_R+gate(PRAF(R))": "H5 R+gate(PRAF(R))",
    "H6_D1+PRAF(D1)": "H6 D1+PRAF(D1)", "I0_GT+PRAF(GT)": "I0 ideal (GT ref)",
    "F0_original_PRAF": "F0 original PRAF", "F1_SFP_fallback": "F1 SFP fallback",
    "F2_fixed_alpha0.75": "F2 fixed a=0.75", "F3_dynamic_gate": "F3 dynamic gate",
    "F_oracle_alpha_diagnostic": "F oracle alpha (diag)", "F_oracle_psnr_diagnostic": "F oracle PSNR (diag)",
    "B4_D_select_digital": "B4 adaptive digital", "H7_B4+PRAF(B4)": "H7 B4+PRAF(B4)",
}


def _read(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(v):
    return float("nan") if v in ("", None, "None", "nan") else float(v)


def save(fig, name: str, caption: str, data_tables: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    INDEX.append({"figure": name, "png": f"figures/{name}.png", "pdf": f"figures/{name}.pdf",
                  "caption": caption, "data_tables": data_tables})
    print("figure", name, flush=True)


def main_results(rows: list[dict]) -> None:
    cfg = "3M_L10"
    arms = ["B0_pure_analog_raw", "B1_analog_sfp_fp32", "B2_pure_digital_D", "B3_pure_digital_D1median",
            "B4_D_select_digital", "H0_D+PRAF(D)", "H1_D+gate(PRAF(D))", "H4_R+PRAF(R)", "H5_R+gate(PRAF(R))",
            "H6_D1+PRAF(D1)", "H7_B4+PRAF(B4)", "I0_GT+PRAF(GT)"]
    lut = {r["arm"]: r for r in rows if r["cfg"] == cfg and r["set"] == "all"}
    x = np.arange(len(arms)); fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    ps = [_float(lut[a]["pooled_psnr"]) for a in arms]; ss = [_float(lut[a]["ssim_mean_allframes"]) for a in arms]
    colors = ["#9e9e9e"] * 5 + ["#4c78a8"] * 6 + ["#e0a800"]
    axes[0].bar(x, ps, color=colors)
    axes[0].set_ylabel("Pooled PSNR (dB)"); axes[0].set_title("Complete video (2700 frames)")
    axes[1].bar(x, ss, color=colors); axes[1].set_ylabel("Mean SSIM"); axes[1].set_title("Complete video SSIM")
    for ax, vals in zip(axes, (ps, ss)):
        ax.set_xticks(x); ax.set_xticklabels([SHORT[a] for a in arms], rotation=32, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=.25)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.2f}" if ax is axes[0] else f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    fig.suptitle("F-RR1  Main condition: analog 300 kSPS/90 dB + measured digital 3 Mbps/90 dB, L=10", fontsize=12)
    fig.tight_layout()
    save(fig, "F-RR1_full_video_main", "Complete-video PSNR and SSIM for frozen-model arms; I0 uses GT reference (oracle).",
         "full_video.csv")


def ablation(rows: list[dict]) -> None:
    cfg = "3M_L10"
    arms = ["B3_pure_digital_D1median", "B4_D_select_digital", "H0_D+PRAF(D)", "H1_D+gate(PRAF(D))", "H2_R+PRAF(D)",
            "H3_D+PRAF(R)", "H4_R+PRAF(R)", "H5_R+gate(PRAF(R))", "H6_D1+PRAF(D1)", "H7_B4+PRAF(B4)"]
    x = np.arange(len(arms)); width = .26
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    for ax, metric, ylabel in zip(axes, ("pooled_psnr", "ssim_mean_allframes"), ("Pooled PSNR (dB)", "Mean SSIM")):
        for j, (set_name, color, lab) in enumerate((("all", "#4c78a8", "complete video"), ("reference", "#f58518", "K reference slots"), ("nonreference", "#54a24b", "A PRAF targets"))):
            lut = {r["arm"]: _float(r[metric]) for r in rows if r["cfg"] == cfg and r["set"] == set_name}
            ax.bar(x + (j - 1) * width, [lut[a] for a in arms], width, label=lab, color=color)
        ax.set_xticks(x); ax.set_xticklabels([SHORT[a] for a in arms], rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=.25); ax.legend(fontsize=8)
    fig.suptitle("F-RR2  Reference-slot / non-reference / complete-video decomposition (3M/90, L=10)")
    fig.tight_layout()
    save(fig, "F-RR2_ablation_by_set", "H0-H6/B3 decomposed into K reference slots, A PRAF targets and complete-video pooled metrics.",
         "full_video.csv; reference_only.csv; nonreference_only.csv")


def negative_tail() -> None:
    rows = _read(RUN / "per_frame.csv.gz")
    sub = [r for r in rows if r["cfg"] == "3M_L10" and r["is_reference"] == "0"]
    def psr(arm):
        return {(r["scene"], r["frame"]): _float(r["psnr"]) for r in sub if r["arm"] == arm}
    base = psr("B1_analog_sfp_fp32")
    arms = ["H0_D+PRAF(D)", "H1_D+gate(PRAF(D))", "H4_R+PRAF(R)", "H5_R+gate(PRAF(R))", "H7_B4+PRAF(B4)"]
    colors = ["#4c78a8", "#72b7b2", "#e45756", "#f58518", "#54a24b"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for arm, c in zip(arms, colors):
        p = psr(arm); gains = np.array([p[k] - base[k] for k in sorted(base)])
        gains.sort(); cdf = np.arange(1, len(gains) + 1) / len(gains)
        axes[0].plot(gains, cdf, label=f"{SHORT[arm]}  neg={np.mean(gains < 0)*100:.1f}%", color=c, lw=1.8)
    axes[0].axvline(0, color="black", lw=1, ls="--")
    axes[0].set_xlabel("Per-frame PSNR gain vs B1 SFP (dB)"); axes[0].set_ylabel("Empirical CDF")
    axes[0].set_title("Negative-gain CDF (A non-reference frames)"); axes[0].legend(fontsize=8); axes[0].grid(alpha=.25)
    labels = ["min", "q05", "q10", "q25", "median", "mean"]
    for arm, c in zip(arms, colors):
        g = np.array([psr(arm)[k] - base[k] for k in sorted(base)])
        vals = [g.min(), *np.percentile(g, [5, 10, 25, 50]), g.mean()]
        axes[1].plot(range(len(labels)), vals, marker="o", label=SHORT[arm], color=c)
    axes[1].axhline(0, color="black", lw=1, ls="--"); axes[1].set_xticks(range(len(labels))); axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("PSNR gain vs B1 SFP (dB)"); axes[1].set_title("Tail statistics"); axes[1].legend(fontsize=8); axes[1].grid(alpha=.25)
    fig.suptitle("F-RR3  Output reliability interpolation: negative gains and lower tails")
    fig.tight_layout()
    save(fig, "F-RR3_negative_gain_tail", "Per-frame PSNR gain vs B1 SFP for original/gated D and restored-reference PRAF targets.",
         "per_frame.csv.gz; nonreference_only.csv")


def generalization(rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    arms = ["B3_pure_digital_D1median", "B4_D_select_digital", "H0_D+PRAF(D)", "H1_D+gate(PRAF(D))", "H4_R+PRAF(R)", "H7_B4+PRAF(B4)"]
    markers = ["o", "P", "s", "^", "D", "v"]
    left_cfgs = ["1M_L10", "2M_L10", "3M_L10", "4M_L10"]; rates = [1, 2, 3, 4]
    for arm, mk in zip(arms, markers):
        lut = {r["cfg"]: _float(r["pooled_psnr"]) for r in rows if r["set"] == "all" and r["arm"] == arm}
        axes[0].plot(rates, [lut[c] for c in left_cfgs], marker=mk, label=SHORT[arm])
    axes[0].set_xlabel("Measured digital rate (Mbps) at A=90 dB"); axes[0].set_ylabel("Complete-video pooled PSNR (dB)")
    axes[0].set_xticks(rates); axes[0].set_title("Fixed analog 300 kSPS/90, L=10"); axes[0].grid(alpha=.25); axes[0].legend(fontsize=8)
    right_cfgs = ["3M_L5", "3M_L10", "3M_L20"]; ls = [5, 10, 20]
    for arm, mk in zip(arms, markers):
        lut = {r["cfg"]: _float(r["pooled_psnr"]) for r in rows if r["set"] == "all" and r["arm"] == arm}
        axes[1].plot(ls, [lut[c] for c in right_cfgs], marker=mk, label=SHORT[arm])
    axes[1].set_xlabel("Reference schedule L (frames)"); axes[1].set_ylabel("Complete-video pooled PSNR (dB)")
    axes[1].set_xticks(ls); axes[1].set_title("Fixed digital 3 Mbps/90 dB"); axes[1].grid(alpha=.25); axes[1].legend(fontsize=8)
    fig.suptitle("F-RR4  Generalization across digital reference rate and schedule")
    fig.tight_layout()
    save(fig, "F-RR4_rate_density_generalization",
         "Complete-video pooled PSNR across 1-4 Mbps/90 at L10 and L5/10/20 at 3 Mbps/90; fixed weights/val-frozen gates.",
         "full_video.csv")


def receiver_diagnostics() -> None:
    pfrows = _read(RUN / "per_frame.csv.gz")
    main = [r for r in pfrows if r["cfg"] == "3M_L10" and r["is_reference"] == "1"]
    # per-frame K: get real fc from source CSV
    src = RUN.parent.parent / "data" / "robust_reference_20261219" / "receiver_metadata" / "3M_L10_test.csv"
    rmeta = _read(src)
    def psr(arm):
        return {(r["scene"], int(r["frame"])): _float(r["psnr"]) for r in main if r["arm"] == arm}
    d = {a: psr(a) for a in ("B2_pure_digital_D", "B3_pure_digital_D1median", "H4_R+PRAF(R)")}
    fc = np.array([_float(r["frame_correlation"]) for r in rmeta]); keys = [(r["scene"], int(r["frame"])) for r in rmeta]
    qs = np.quantile(fc, [0, .2, .4, .6, .8, 1.0]); qs[-1] += 1e-9
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    mids, bins = [], []
    for b in range(5):
        sel = (fc >= qs[b]) & (fc < qs[b + 1]); bins.append(sel); mids.append(fc[sel].mean())
    for arm, lab, c in zip(d, ("B2 digital D", "B3 digital D1 median", "H4 R+PRAF(R) K output"), ("#e45756", "#4c78a8", "#54a24b")):
        vals = [np.mean([d[arm][k] for k, s in zip(keys, sel) if s]) for sel in bins]
        axes[0].plot(mids, vals, marker="o", label=lab, color=c)
    axes[0].set_xlabel("Measured frame_correlation (mean in quintile)"); axes[0].set_ylabel("Reference-slot mean PSNR (dB)")
    axes[0].set_title("Real demodulation diagnostic vs reference quality"); axes[0].grid(alpha=.25); axes[0].legend(fontsize=8)
    # Gate alpha distribution from per-frame rows.
    for arm, c in (("H1_D+gate(PRAF(D))", "#4c78a8"), ("H5_R+gate(PRAF(R))", "#f58518")):
        aa = [_float(r["alpha"]) for r in pfrows if r["cfg"] == "3M_L10" and r["arm"] == arm and r["alpha"] not in ("", "nan")]
        axes[1].hist(aa, bins=20, alpha=.6, label=SHORT[arm], color=c, density=True)
    axes[1].set_xlabel("Predicted gate alpha (A non-reference)"); axes[1].set_ylabel("Density")
    axes[1].set_title("Validation-frozen F3 / H5 gate alpha"); axes[1].grid(alpha=.25); axes[1].legend(fontsize=8)
    fig.suptitle("F-RR5  Receiver-visible diagnostics and gate behavior (descriptive; scene difficulty may confound)")
    fig.tight_layout()
    save(fig, "F-RR5_receiver_diagnostics_gate",
         "Left: reference-slot quality grouped by measured frame_correlation quintile (descriptive, confounded). Right: gate alpha distribution.",
         "receiver_metadata/3M_L10_test.csv; per_frame.csv.gz; reference_only.csv")


def runtime_fig() -> None:
    rows = _read(RUN / "runtime.csv")
    sel = [r for r in rows if r["component"] in ("sfp_fp32_eval", "praf_frozen_inference") and r["split"] == "test"]
    labels = ["SFP FP32"] + [f"PRAF {r['cfg']} {r['variant']}" for r in sel if r["component"] == "praf_frozen_inference"]
    vals = [next(_float(r["seconds_per_frame"]) for r in sel if r["component"] == "sfp_fp32_eval")]
    vals += [_float(r["seconds_per_frame"]) for r in sel if r["component"] == "praf_frozen_inference"]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.bar(range(len(vals)), vals, color="#4c78a8")
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Measured inference seconds per frame (offline GPU)")
    ax.set_title("F-RR6  Measured model inference cost (does not include Farneback/caching/evaluation)")
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    save(fig, "F-RR6_runtime_inference_cost", "Measured seconds/frame from archived inference receipts; wall-clock estimates and look-ahead are in runtime.csv.",
         "runtime.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()
    full = _read(RUN / "full_video.csv")
    ref = _read(RUN / "reference_only.csv")
    non = _read(RUN / "nonreference_only.csv")
    allrows = full + ref + non
    tasks = {"main": lambda: main_results(full), "ablation": lambda: ablation(allrows),
             "tail": negative_tail, "generalization": lambda: generalization(full),
             "diagnostics": receiver_diagnostics, "runtime": runtime_fig}
    for name, fn in tasks.items():
        if args.only and name not in args.only:
            continue
        fn()
    if not args.only or "index" in args.only:
        with (RUN / "figure_index.csv").open("w", newline="", encoding="utf-8") as handle:
            w = csv.DictWriter(handle, fieldnames=["figure", "png", "pdf", "caption", "data_tables"])
            w.writeheader(); w.writerows(INDEX)
        (RUN / "figures" / "captions.md").write_text(
            "\n\n".join(f"## {x['figure']}\n\n{x['caption']}\n\nData: `{x['data_tables']}`" for x in INDEX) + "\n",
            encoding="utf-8")


if __name__ == "__main__":
    main()
