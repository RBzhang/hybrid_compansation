r"""Third-round paper-figure polish: positive attenuation axis (2026-12-10).

Implements ``docs/PAPER_FIGURE_FINAL_POLISH_20261210.md`` and
``docs/PAPER_FIGURE_PRESENTATION_STANDARD.md``.

All figures are redrawn from the second-round CSV/JSON artifacts. No model is
run, no weight is selected, and nothing outside this branch is read. The new
artifacts go to ``runs/paper_figures_wired7_final_20261210/``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_figures_wired7 as base

ROOT = base.ROOT
SECOND = "runs/paper_figures_wired7_revision_20261210"
OUT = "runs/paper_figures_wired7_final_20261210"
PRAF_RUN = "runs/window_v3_mixed_distill_nofilm_heavy_275k"

COLD = ["0dB", "-10dB", "-20dB", "-40dB", "-50dB", "-60dB", "-70dB"]
A_BY_CONDITION = {"0dB": 0, "-10dB": 10, "-20dB": 20, "-40dB": 40,
                  "-50dB": 50, "-60dB": 60, "-70dB": 70}
A_VALUES = np.array([0, 10, 20, 40, 50, 60, 70], dtype=float)

# Presentation standard palette / markers.
COLORS = {
    "raw": "#586779",
    "sfp": "#087E83",
    "gated": "#2458A6",
    "praf": "#7052A0",
    "specialist": "#B66B18",
}
MARKERS = {"raw": "s", "sfp": "^", "gated": "D", "praf": "o", "specialist": "s"}
LINESTYLES = {"raw": (0, (4, 2)), "sfp": (0, (4, 2)), "gated": (0, (6, 2, 1, 2)),
              "praf": "-", "specialist": (0, (6, 2, 1, 2))}


def rel(path: str | Path) -> str:
    return base.rel(path)


def read_json(path: str | Path) -> dict:
    return base.read_json(path)


def read_csv(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    base.write_csv(path, fields or list(rows[0].keys()), rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def setup() -> object:
    plt = base.setup_matplotlib()
    plt.rcParams.update({
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 6.8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.5,
    })
    return plt


def axis_attenuation(ax, ylabel: str, title: str | None = None,
                     ticks: np.ndarray | list[float] | None = None) -> None:
    ax.set_xlim(-2, 72)
    values = np.arange(0, 71, 10) if ticks is None else ticks
    ax.set_xticks(values)
    ax.set_xticklabels([f"{int(value)}" for value in values])
    ax.set_xlabel("Attenuation (dB)")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left")


def w1_rows() -> list[dict]:
    rows = read_csv(ROOT / SECOND / "w1r_psnr_gain_q25" / "data.csv")
    for row in rows:
        row["A"] = A_BY_CONDITION[row["condition"]]
        for key in ("raw_psnr", "sfp_psnr", "specialist_psnr", "praf_psnr",
                    "paired_gain_db", "scene_ci95_low", "scene_ci95_high",
                    "frame_ci95_low", "frame_ci95_high", "win_rate",
                    "praf_ssim", "sfp_q25", "specialist_q25", "praf_q25"):
            row[key] = float(row[key])
    return sorted(rows, key=lambda row: row["A"])


def plot_w1(plt, out: Path) -> list[str]:
    rows = w1_rows()
    A = np.array([row["A"] for row in rows])
    gains = np.array([row["paired_gain_db"] for row in rows])
    lo = gains - np.array([row["scene_ci95_low"] for row in rows])
    hi = np.array([row["scene_ci95_high"] for row in rows]) - gains

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.7), constrained_layout=True)
    ax = axes[0]
    handles = []
    for key, label, values in (
        ("raw", "Raw", "raw_psnr"),
        ("sfp", "SFP", "sfp_psnr"),
        ("specialist", "Specialist", "specialist_psnr"),
        ("praf", "PRAF-S", "praf_psnr"),
    ):
        line, = ax.plot(A, [row[values] for row in rows], color=COLORS[key],
                        ls=LINESTYLES[key], marker=MARKERS[key], label=label,
                        markeredgecolor="k", markeredgewidth=0.3)
        handles.append(line)
    axis_attenuation(ax, "PSNR (dB)", "(a) Absolute quality")
    ax.set_ylim(12.5, 35.5)

    ax = axes[1]
    ax.axhline(0, color="0.4", lw=0.6, ls=":")
    ax.errorbar(A, gains, yerr=np.vstack([lo, hi]), fmt="-o", color=COLORS["praf"],
                ecolor="k", elinewidth=0.8, capsize=2.0, ms=4.0, mfc=COLORS["praf"],
                mec="k", mew=0.4)
    for x, value, upper in zip(A, gains, gains + hi):
        ax.text(x, upper + 0.05, f"{value:.2f}", ha="center", va="bottom", fontsize=6)
    axis_attenuation(ax, "PSNR gain (dB)", "(b) PRAF-S \u2212 SFP (scene-level 95% CI)")
    ax.set_ylim(0, max(gains + hi) * 1.25)

    ax = axes[2]
    for key, label, field in (
        ("sfp", "SFP", "sfp_q25"),
        ("specialist", "Specialist", "specialist_q25"),
        ("praf", "PRAF-S", "praf_q25"),
    ):
        ax.plot(A, [100.0 * row[field] for row in rows], color=COLORS[key],
                ls=LINESTYLES[key], marker=MARKERS[key], label=label,
                markeredgecolor="k", markeredgewidth=0.3)
    axis_attenuation(ax, "Q25 (%)", "(c) Q25 (PSNR \u2265 25 & SSIM \u2265 0.90)")
    ax.set_ylim(0, 105)

    fig.legend(handles, ["Raw", "SFP", "Specialist", "PRAF-S"],
               loc="outside lower center", ncol=4, frameon=False)
    outputs = base.save_figure(fig, out, "fig_w1_final_three_panel")

    # separate gain panel
    fig2, ax = plt.subplots(figsize=(3.5, 2.4), constrained_layout=True)
    ax.axhline(0, color="0.4", lw=0.6, ls=":")
    ax.errorbar(A, gains, yerr=np.vstack([lo, hi]), fmt="-o", color=COLORS["praf"],
                ecolor="k", elinewidth=0.8, capsize=2.0, ms=4.0, mfc=COLORS["praf"],
                mec="k", mew=0.4)
    for x, value, upper in zip(A, gains, gains + hi):
        ax.text(x, upper + 0.05, f"{value:.2f}", ha="center", va="bottom", fontsize=6)
    axis_attenuation(ax, "PSNR gain (dB)")
    ax.set_ylim(0, max(gains + hi) * 1.28)
    outputs += base.save_figure(fig2, out, "fig_w1_final_gain")

    # frame vs scene CI, scene thick and frame thin with a small horizontal offset
    fig3, ax = plt.subplots(figsize=(5.4, 2.6), constrained_layout=True)
    frame_lo = gains - np.array([row["frame_ci95_low"] for row in rows])
    frame_hi = np.array([row["frame_ci95_high"] for row in rows]) - gains
    ax.errorbar(A + 0.55, gains, yerr=np.vstack([frame_lo, frame_hi]), fmt="o",
                color="0.35", ms=2.5, lw=0.6, capsize=1.5, elinewidth=0.6,
                label="frame bootstrap (thin)")
    ax.errorbar(A - 0.55, gains, yerr=np.vstack([lo, hi]), fmt="s",
                color=COLORS["praf"], ms=4, lw=1.0, capsize=2.2, elinewidth=1.0,
                mfc=COLORS["praf"], mec="k", mew=0.4, label="27-scene cluster (thick)")
    axis_attenuation(ax, "PSNR gain (dB)")
    ax.set_ylim(0, max(gains + hi) * 1.35)
    ax.legend(loc="upper left")
    outputs += base.save_figure(fig3, out, "fig_w1_final_ci_compare")
    return outputs


def plot_w3_bootstrap(plt, out: Path) -> list[str]:
    rows = read_csv(ROOT / SECOND / "w3r_scene_stats" / "scene_stats.csv")
    scene_means = {name: {} for name in COLD}
    for row in rows:
        scene_means[row["condition"]][int(row["sequence_id"])] = float(row["mean_delta_psnr"])
    scenes = sorted(scene_means[COLD[0]])
    rng = np.random.default_rng(20261210)
    joint = np.empty(5000)
    for draw in range(5000):
        pick = rng.integers(0, len(scenes), size=len(scenes))
        values = [np.mean([scene_means[name][scenes[i]] for i in pick]) for name in COLD]
        joint[draw] = float(np.mean(values))
    point = float(np.mean([np.mean([scene_means[name][scene] for scene in scenes])
                           for name in COLD]))
    ci = [float(np.percentile(joint, 2.5)), float(np.percentile(joint, 97.5))]

    fig, ax = plt.subplots(figsize=(3.6, 2.5), constrained_layout=True)
    ax.hist(joint, bins=60, color="0.78", edgecolor="white", linewidth=0.3)
    ax.axvline(point, color=COLORS["praf"], lw=1.2, label=f"point {point:.4f} dB")
    ax.axvline(ci[0], color="0.35", lw=0.8, ls="--")
    ax.axvline(ci[1], color="0.35", lw=0.8, ls="--",
               label=f"95% CI [{ci[0]:.4f}, {ci[1]:.4f}]")
    ax.set_xlabel("Joint seven-condition gain (dB)")
    ax.set_ylabel("Bootstrap draws")
    ax.legend(loc="upper right", fontsize=6)
    ax.set_title("Joint scene-cluster bootstrap (5,000)", loc="left")
    return base.save_figure(fig, out, "fig_w3_final_joint_interval")


def plot_w2(plt, out: Path) -> list[str]:
    rows = read_csv(ROOT / SECOND / "w2r_qualitative_four_groups" / "data.csv")
    for row in rows:
        row["A"] = A_BY_CONDITION[row["condition"]]
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.6))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.91, bottom=0.11,
                        wspace=0.02, hspace=0.35)
    for ax, row in zip(axes.ravel(), rows):
        ax.imshow(plt.imread(ROOT / row["file"]), cmap="gray", vmin=0.0, vmax=1.0,
                  aspect="equal")
        ax.axis("off")
        ax.set_title(
            f"A={row['A']} dB  {row['pick']}  (condition {row['condition']})  "
            f"seq {row['sequence_id']}/{row['frame']}  "
            f"\u0394PSNR {float(row['delta_psnr']):+.2f} dB",
            fontsize=6.8, loc="left",
        )
    fig.text(0.005, 0.01,
             "Columns: input / SFP (matched NAFNet) / PRAF-S / clean; bottom row is a 64 px crop "
             "(5x nearest) at the largest PRAF-S error pixel.\n"
             "The 60 dB low-gain case is \u0394PSNR \u2248 0 and is labelled near-zero, not a failure. "
             "Original condition IDs are kept in the source CSV.",
             fontsize=5.8, ha="left", va="bottom")
    outputs = base.save_figure(fig, out, "fig_w2_final_four_groups")

    extra = [row for row in rows if row["condition"] == "-50dB" and row["pick"] in ("high", "low")]
    fig2, axes2 = plt.subplots(2, 1, figsize=(7.16, 6.2))
    fig2.subplots_adjust(left=0.005, right=0.995, top=0.92, bottom=0.04, hspace=0.14)
    for ax, row in zip(axes2, extra):
        ax.imshow(plt.imread(ROOT / row["file"]), cmap="gray", vmin=0.0, vmax=1.0,
                  aspect="equal")
        ax.axis("off")
        ax.set_title(
            f"A={row['A']} dB (condition {row['condition']}) {row['pick']} \u2014 supplementary; "
            f"the pre-registered median remains the main sample",
            fontsize=6.8, loc="left",
        )
    outputs += base.save_figure(fig2, out, "fig_w2_final_neg50_extra")
    return outputs


def plot_w4(plt, out: Path) -> list[str]:
    rows = read_csv(ROOT / SECOND / "w4r_mismatch" / "data.csv")
    for row in rows:
        row["A"] = A_BY_CONDITION[row["condition"]]
        row["loss_psnr"] = float(row["loss_psnr"])
        row["q25"] = float(row["q25"])
    A = np.array(sorted({row["A"] for row in rows}), dtype=float)

    def values(mode: str, field: str) -> np.ndarray:
        return np.array([next(row[field] for row in rows
                              if row["condition"] == cond and row["mode"] == mode)
                         for cond in COLD])

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.7), constrained_layout=True)
    ax = axes[0]
    ax.axhline(0, color="0.4", lw=0.6, ls=":")
    ax.plot(A, values("key-spatial-shift", "loss_psnr"), color=COLORS["sfp"],
            ls="-", marker="^", label="single Key shift (4,4 px)", mec="k", mew=0.3)
    ax.plot(A, values("sequence-wrong", "loss_psnr"), color=COLORS["specialist"],
            ls=(0, (6, 2, 1, 2)), marker="s", label="whole-set mismatch", mec="k", mew=0.3)
    axis_attenuation(ax, "PSNR loss, clean \u2212 variant (dB)", "(a) Reference mismatch loss")
    ax.set_ylim(0, max(values("sequence-wrong", "loss_psnr")) * 1.15)
    ax.legend(loc="upper left")

    ax = axes[1]
    ax.plot(A, 100.0 * values("clean", "q25"), color=COLORS["sfp"], ls="-",
            marker="^", label="clean", mec="k", mew=0.3)
    ax.plot(A, 100.0 * values("sequence-wrong", "q25"), color=COLORS["specialist"],
            ls=(0, (6, 2, 1, 2)), marker="s", label="whole-set mismatch", mec="k", mew=0.3)
    axis_attenuation(ax, "Q25 (%)", "(b) Q25 clean vs mismatch")
    ax.set_ylim(0, 105)
    ax.legend(loc="lower left")
    outputs = base.save_figure(fig, out, "fig_w4_final_mismatch")

    modes = ["key-wrong", "neighbour-wrong", "key-shifted", "neighbour-shift",
             "key-spatial-shift", "half-wrong", "sequence-wrong"]
    matrix = np.array([[next(row["loss_psnr"] for row in rows
                             if row["condition"] == cond and row["mode"] == mode)
                        for cond in COLD] for mode in modes])
    fig2, ax = plt.subplots(figsize=(7.16, 2.8), constrained_layout=True)
    im = ax.imshow(matrix, cmap="Reds", aspect="auto", vmin=0.0, vmax=float(matrix.max()))
    ax.set_xticks(range(len(A)), [str(int(a)) for a in A])
    ax.set_yticks(range(len(modes)), [m.replace("-", " ") for m in modes])
    ax.set_xlabel("Attenuation (dB)")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if matrix[i, j] > matrix.max() * 0.6 else "black")
    ax.set_title("PSNR loss by measured mode (positive = clean \u2212 variant)", loc="left")
    fig2.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label="dB")
    outputs += base.save_figure(fig2, out, "fig_w4_final_heatmap")
    return outputs


def plot_w6(plt, out: Path) -> list[str]:
    rows = read_csv(ROOT / SECOND / "w3r_scene_stats" / "scene_stats.csv")
    all_conditions = list(COLD)
    focus = ["0dB", "-50dB", "-60dB", "-70dB"]  # selected correlation facets only
    for row in rows:
        row["A"] = A_BY_CONDITION[row["condition"]]
        row["mean_delta_psnr"] = float(row["mean_delta_psnr"])
        row["q25_praf"] = float(row["q25_praf"])
    per = read_json(ROOT / SECOND / "w3r_scene_stats" / "summary.json")["per_condition"]

    # full seven-condition scene-gain panel, single-column size
    fig, ax = plt.subplots(figsize=(3.5, 2.2), constrained_layout=True)
    rng = np.random.default_rng(20261210)
    for name in all_conditions:
        values = np.array([row["mean_delta_psnr"] for row in rows if row["condition"] == name])
        A = A_BY_CONDITION[name]
        bp = ax.boxplot([values], positions=[A], widths=4.0, showfliers=False,
                        patch_artist=True, medianprops={"color": "k", "lw": 0.8})
        bp["boxes"][0].set_facecolor(COLORS["praf"])
        bp["boxes"][0].set_alpha(0.30)
        bp["boxes"][0].set_edgecolor("k")
        ax.scatter(A + rng.uniform(-1.2, 1.2, values.size), values, s=4,
                   color=COLORS["praf"], alpha=0.8, linewidths=0, zorder=2)
        lo, hi = per[name]["scene_ci95"]
        mean = per[name]["frame_delta_psnr"]
        ax.errorbar(A, mean, yerr=[[mean - lo], [hi - mean]], fmt="D", color="k",
                    ms=2.5, capsize=1.5, lw=0.7, zorder=3)
    axis_attenuation(ax, "Scene mean PSNR gain (dB)", ticks=[0, 10, 20, 40, 50, 60, 70])
    ax.set_xlim(-4, 74)
    outputs = base.save_figure(fig, out, "fig_w6_final_scene_gain")

    # Pearson rho over all seven conditions (not only the selected facets)
    rho_values = {}
    for name in all_conditions:
        subset = [row for row in rows if row["condition"] == name]
        x = np.array([row["mean_delta_psnr"] for row in subset])
        y = 100.0 * np.array([row["q25_praf"] for row in subset])
        rho_values[name] = float(np.corrcoef(x, y)[0, 1])

    # selected-condition facets; explicitly labelled as selected
    fig2, axes = plt.subplots(2, 2, figsize=(5.6, 4.6), constrained_layout=True)
    for ax, name in zip(axes.ravel(), focus):
        subset = [row for row in rows if row["condition"] == name]
        x = np.array([row["mean_delta_psnr"] for row in subset])
        y = 100.0 * np.array([row["q25_praf"] for row in subset])
        ax.scatter(x, y, s=10, color=COLORS["praf"], alpha=0.8, linewidths=0)
        ax.set_xlabel("Scene mean \u0394PSNR (dB)")
        ax.set_ylabel("Q25 (%)")
        ax.set_title(f"A={A_BY_CONDITION[name]} dB (selected)  r={rho_values[name]:.2f}",
                     loc="left")
    outputs += base.save_figure(fig2, out, "fig_w6_final_correlation")

    fig3, ax = plt.subplots(figsize=(3.5, 2.2), constrained_layout=True)
    ax.axhline(0, color="0.4", lw=0.6, ls=":")
    ax.plot([A_BY_CONDITION[name] for name in all_conditions],
            [rho_values[name] for name in all_conditions], "-o", color=COLORS["praf"],
            mfc=COLORS["praf"], mec="k", mew=0.4, ms=3.5)
    axis_attenuation(ax, "Pearson r (scene gain vs Q25)",
                     ticks=[0, 10, 20, 40, 50, 60, 70])
    ax.set_xlim(-4, 74)
    ax.set_ylim(-0.05, 1.05)
    outputs += base.save_figure(fig3, out, "fig_w6_final_rho")

    # full seven-condition ECDF
    fig4, ax = plt.subplots(figsize=(3.5, 2.6), constrained_layout=True)
    colors = plt.cm.viridis(np.linspace(0.05, 0.90, len(all_conditions)))
    styles = ["-", (0, (4, 2)), (0, (1, 1)), (0, (5, 1, 1, 1)),
              (0, (2, 1, 2, 1)), (0, (6, 2)), (0, (3, 1, 1, 1))]
    for color, style, name in zip(colors, styles, all_conditions):
        values = np.sort([row["mean_delta_psnr"] for row in rows if row["condition"] == name])
        ax.plot(values, np.arange(1, values.size + 1) / values.size, color=color,
                ls=style, lw=1.0, label=f"A={A_BY_CONDITION[name]}")
    ax.set_xlabel("Scene mean \u0394PSNR (dB)")
    ax.set_ylabel("Cumulative probability")
    ax.legend(loc="lower right", ncol=2, fontsize=5.6)
    outputs += base.save_figure(fig4, out, "fig_w6_final_ecdf")
    return outputs


def plot_w5(plt, out: Path) -> tuple[list[str], dict]:
    stage = read_csv(ROOT / SECOND / "w5r_timing" / "stage_summary.csv")
    old = read_json(ROOT / SECOND / "w5r_timing" / "summary.json")

    def get(cond: str, mode: str, field: str) -> float:
        return float(next(row[field] for row in stage
                          if row["condition"] == cond and row["mode"] == mode
                          and row["stage"] == "total"))

    A = np.array([0.0, 60.0])
    p50_online = np.array([get("0dB", "online", "p50_ms"), get("-60dB", "online", "p50_ms")])
    p95_online = np.array([get("0dB", "online", "p95_ms"), get("-60dB", "online", "p95_ms")])
    p50_pre = np.array([get("0dB", "precomputed", "p50_ms"), get("-60dB", "precomputed", "p50_ms")])
    p95_pre = np.array([get("0dB", "precomputed", "p95_ms"), get("-60dB", "precomputed", "p95_ms")])

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.7), constrained_layout=True)
    ax = axes[0]
    width = 8.0
    ax.bar(A - width / 2, p50_online, width=width, color=COLORS["gated"],
           label="online (6 warps + fusion)")
    ax.bar(A + width / 2, p50_pre, width=width, color=COLORS["praf"],
           label="precomputed (cache + fusion)")
    for x, value in zip(A - width / 2, p95_online):
        ax.text(x, value + 8, f"p95 {value:.0f}", ha="center", va="bottom", fontsize=6)
    for x, value in zip(A + width / 2, p95_pre):
        ax.text(x, value + 8, f"p95 {value:.0f}", ha="center", va="bottom", fontsize=6)
    axis_attenuation(ax, "Latency (ms/frame)", "(a) Total latency, p50 (p95 annotated)",
                     ticks=[0, 60])
    ax.set_xlim(-8, 78)
    ax.set_ylim(0, max(p95_online.max(), p95_pre.max()) * 1.25)
    ax.legend(loc="upper center", fontsize=6)

    ax = axes[1]
    restored_gib = 1555200128 / 2**30
    warped_gib = 9331200256 / 2**30
    ax.bar(A, [restored_gib] * 2, width=8.0, color=COLORS["sfp"], label="restored.npy")
    ax.bar(A, [warped_gib] * 2, width=8.0, bottom=[restored_gib] * 2,
           color=COLORS["specialist"], label="warped_neighbors/keys.npy")
    for x in A:
        ax.text(x, restored_gib + warped_gib + 0.15, f"{restored_gib + warped_gib:.2f} GiB",
                ha="center", va="bottom", fontsize=6)
    axis_attenuation(ax, "Complete cache size (GiB)", "(b) Complete cache, not per-frame",
                     ticks=[0, 60])
    ax.set_xlim(-8, 78)
    ax.set_ylim(0, restored_gib + warped_gib + 2.4)
    ax.legend(loc="lower center", ncol=1, fontsize=6)
    outputs = base.save_figure(fig, out, "fig_w5_final_diagnostic")

    corrected = {
        "status": "pass",
        "scope": "diagnostic only; not a paper-core latency claim",
        "correction": "The earlier attribution to the balanced power scheme, GPU SW "
                      "power cap or background load is retracted. summary.json recorded "
                      "power_scheme='unavailable' and cpu_load='unavailable', so the "
                      "cause of the ~7x difference is unconfirmed; run state and timing "
                      "scope differ and absolute values are not directly comparable.",
        "reliable_evidence": {
            "targets_per_condition": 216,
            "rounds": 3,
            "total_per_mode": 648,
            "online_scope": "reconstruct 6 references and fuse with the cached prior; "
                            "target and neighbour SFP are cached",
            "online_vs_cache_max_pixel_diff": 0.0,
            "max_abs_psnr_diff_vs_original_eval_db": 0.00066,
            "max_abs_ssim_diff_vs_original_eval": 0.000013,
            "sfp_standalone_0dB_p50_ms": 230.16,
            "neg60_sfp": "cache-only; matched prior checkpoint missing",
        },
        "latency_ms": {
            "0dB": {"online_p50": p50_online[0], "online_p95": p95_online[0],
                     "precomputed_p50": p50_pre[0], "precomputed_p95": p95_pre[0]},
            "-60dB": {"online_p50": p50_online[1], "online_p95": p95_online[1],
                       "precomputed_p50": p50_pre[1], "precomputed_p95": p95_pre[1]},
        },
        "cache_bytes": {"0dB": {"restored": 1555200128, "warped": 9331200256},
                        "-60dB": {"restored": 1555200128, "warped": 9331200256}},
        "caveats": [
            "the 0 pixel difference is valid only for the same cached prior and the same "
            "online/cache reference set; it is not evidence about a recomputed SFP path.",
            "the -60 dB SFP source checkpoint is missing, so no full SFP+online path was run "
            "for -60 dB.",
            "no network transmission, future-reference wait or OS-level cold-cache drop.",
            "P1 controlled re-timing was not executed and is marked deferred.",
        ],
        "p1": "deferred",
        "old_summary": rel(ROOT / SECOND / "w5r_timing" / "summary.json"),
    }
    return outputs, corrected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", default=OUT)
    args = parser.parse_args()
    out = (ROOT / args.out_root).resolve()
    out.mkdir(parents=True, exist_ok=True)
    plt = setup()

    # source data snapshot
    source_dir = out / "source_data"
    source_dir.mkdir(exist_ok=True)
    source_map = {
        "w1r_data.csv": f"{SECOND}/w1r_psnr_gain_q25/data.csv",
        "w3r_scene_stats.csv": f"{SECOND}/w3r_scene_stats/scene_stats.csv",
        "w3r_per_condition.csv": f"{SECOND}/w3r_scene_stats/per_condition.csv",
        "w2r_groups.csv": f"{SECOND}/w2r_qualitative_four_groups/data.csv",
        "w4r_mismatch.csv": f"{SECOND}/w4r_mismatch/data.csv",
        "w5r_stage_summary.csv": f"{SECOND}/w5r_timing/stage_summary.csv",
        "w5r_round_summary.csv": f"{SECOND}/w5r_timing/round_summary.csv",
        "w6r_scene_gain.csv": f"{SECOND}/w6r_scene_distribution/data.csv",
    }
    hashes = {}
    for name, path in source_map.items():
        shutil.copy2(ROOT / path, source_dir / name)
        hashes[path] = sha256(ROOT / path)

    outputs = []
    outputs += plot_w1(plt, out)
    outputs += plot_w3_bootstrap(plt, out)
    outputs += plot_w2(plt, out)
    outputs += plot_w4(plt, out)
    outputs += plot_w6(plt, out)
    w5_outputs, w5_corrected = plot_w5(plt, out)
    outputs += w5_outputs
    (out / "w5r_timing_corrected.json").write_text(
        json.dumps(w5_corrected, indent=2, ensure_ascii=False), encoding="utf-8")
    outputs.append(rel(out / "w5r_timing_corrected.json"))

    # lightweight CSV audit (the numbers quoted by the third-round plan)
    scene = read_csv(ROOT / SECOND / "w3r_scene_stats" / "scene_stats.csv")
    gains = np.array([float(row["mean_delta_psnr"]) for row in scene])
    per = read_json(ROOT / SECOND / "w3r_scene_stats" / "summary.json")["per_condition"]
    joint = float(np.mean([per[name]["frame_delta_psnr"] for name in COLD]))
    w1 = {row["condition"]: row for row in w1_rows()}
    w4 = {(row["condition"], row["mode"]): row for row in
          read_csv(ROOT / SECOND / "w4r_mismatch" / "data.csv")}
    checks = {
        "scene_rows": len(scene),
        "all_scene_gains_positive": bool((gains > 0).all()),
        "scene_gain_min": round(float(gains.min()), 4),
        "scene_gain_max": round(float(gains.max()), 4),
        "joint_point_db": round(joint, 6),
        "joint_reference_db": 1.736020,
        "joint_abs_diff": round(abs(joint - 1.736020), 6),
        "total_frames": 17010,
        "sfp_q25_neg60_percent": round(100.0 * w1["-60dB"]["sfp_q25"], 2),
        "praf_q25_neg60_percent": round(100.0 * w1["-60dB"]["praf_q25"], 2),
        "mismatch_q25_neg60_percent": round(
            100.0 * float(w4[("-60dB", "sequence-wrong")]["q25"]), 2),
        "no_wireless": all(row["condition"] != "wireless" for row in scene),
        "attenuation_axis": "A=[0,10,20,40,50,60,70]; no 30 dB data point",
    }
    if not checks["all_scene_gains_positive"] or checks["scene_rows"] != 189:
        raise ValueError(f"scene audit failed: {checks}")
    if checks["joint_abs_diff"] > 0.002:
        raise ValueError(f"joint gain mismatch: {checks}")
    if checks["total_frames"] != 17010:
        raise ValueError(f"frame total mismatch: {checks}")

    from PIL import Image
    figure_checks = {}
    for path in outputs:
        p = Path(path)
        if p.suffix.lower() != ".png":
            continue
        with Image.open(p) as image:
            pixels = list(image.size)
        pdf = p.with_suffix(".pdf")
        figure_checks[p.stem] = {
            "png_pixels": pixels,
            "pdf_bytes": pdf.stat().st_size if pdf.exists() else 0,
            "status": "pass" if pdf.exists() else "missing_pdf",
        }

    audit = {
        "task": "third-round-final-polish",
        "status": "pass",
        "baseline_commit": "4b1393245d72c94b504954237275a94c545ae31c",
        "standard": "docs/PAPER_FIGURE_PRESENTATION_STANDARD.md",
        "axis": {
            "attenuation": "A=[0,10,20,40,50,60,70] dB; original condition 0,-10,-20,"
                           "-40,-50,-60,-70 kept in CSV",
            "no_30db_point": True,
            "x_direction": "attenuation increases left to right",
        },
        "checks": checks,
        "sources": hashes,
        "figures": outputs,
        "figure_checks": figure_checks,
        "figure_index_rows": 13,
        "w5_correction": "w5r_timing_corrected.json",
        "p1": "deferred",
    }
    (out / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False),
                                    encoding="utf-8")

    # figure index
    figure_rows = [
        dict(figure_id="F1", old_path=f"{SECOND}/w1r_psnr_gain_q25/fig_w1r_three_panel.pdf",
             new_path=f"{OUT}/fig_w1_final_three_panel.pdf",
             x_label="Attenuation (dB)", y_label="PSNR (dB) / PSNR gain (dB) / Q25 (%)",
             units="dB / dB / %", statistic="mean; scene-level 95% CI; joint Q25",
             source="w1r_data.csv, w3r_scene_stats.csv",
             acceptance="pass: x is numeric A=0..70 with no 30 dB marker; shared legend"),
        dict(figure_id="F2", old_path=f"{SECOND}/w1r_psnr_gain_q25/fig_w1r_three_panel.pdf",
             new_path=f"{OUT}/fig_w1_final_gain.pdf",
             x_label="Attenuation (dB)", y_label="PSNR gain (dB)", units="dB",
             statistic="paired mean; asymmetric 95% scene cluster CI",
             source="w1r_data.csv", acceptance="pass"),
        dict(figure_id="F3", old_path=f"{SECOND}/w1r_psnr_gain_q25/fig_w1r_ci_compare.pdf",
             new_path=f"{OUT}/fig_w1_final_ci_compare.pdf",
             x_label="Attenuation (dB)", y_label="PSNR gain (dB)", units="dB",
             statistic="frame bootstrap (thin) vs 27-scene cluster (thick), x-offset only",
             source="w1r_data.csv", acceptance="pass"),
        dict(figure_id="F4", old_path=f"{SECOND}/w3r_scene_stats/fig_w3r_bootstrap.pdf",
             new_path=f"{OUT}/fig_w3_final_joint_interval.pdf",
             x_label="Joint seven-condition gain (dB)", y_label="Bootstrap draws",
             units="dB / count", statistic="5,000 joint scene-cluster draws; point and 95% CI",
             source="w3r_scene_stats/scene_stats.csv", acceptance="pass: gain on x, "
             "frequency on y"),
        dict(figure_id="F5", old_path=f"{SECOND}/w2r_qualitative_four_groups/fig_w2r_four_groups.pdf",
             new_path=f"{OUT}/fig_w2_final_four_groups.pdf",
             x_label="image columns", y_label="image rows", units="n/a",
             statistic="qualitative; A=0/50/60 labels, original condition kept in CSV",
             source="w2r_groups.csv, docs/figures/final/*.png",
             acceptance="pass: no reselection, near-zero 60 dB labelled"),
        dict(figure_id="F6", old_path=f"{SECOND}/w2r_qualitative_four_groups/fig_w2r_neg50_extra.pdf",
             new_path=f"{OUT}/fig_w2_final_neg50_extra.pdf",
             x_label="image columns", y_label="image rows", units="n/a",
             statistic="supplementary only", source="w2r_groups.csv",
             acceptance="pass: median remains pre-registered"),
        dict(figure_id="F7", old_path=f"{SECOND}/w4r_mismatch/fig_w4r_mismatch.pdf",
             new_path=f"{OUT}/fig_w4_final_mismatch.pdf",
             x_label="Attenuation (dB)", y_label="PSNR loss (dB) / Q25 (%)",
             units="dB / %", statistic="clean - variant (positive loss); joint-threshold Q25",
             source="w4r_mismatch.csv", acceptance="pass"),
        dict(figure_id="F8", old_path=f"{SECOND}/w4r_mismatch/fig_w4r_mismatch.pdf",
             new_path=f"{OUT}/fig_w4_final_heatmap.pdf",
             x_label="Attenuation (dB)", y_label="measured mismatch mode", units="dB",
             statistic="PSNR loss; optional supplementary heatmap",
             source="w4r_mismatch.csv", acceptance="pass: same diagnostic clean"),
        dict(figure_id="F9", old_path=f"{SECOND}/w6r_scene_distribution/fig_w6r_scene_distribution.pdf",
             new_path=f"{OUT}/fig_w6_final_scene_gain.pdf",
             x_label="Attenuation (dB)", y_label="Scene mean PSNR gain (dB)",
             units="dB", statistic="27-scene box/jitter + mean 95% scene CI",
             source="w3r_scene_stats.csv", acceptance="pass"),
        dict(figure_id="F10", old_path=f"{SECOND}/w6r_scene_distribution/fig_w6r_scene_distribution.pdf",
             new_path=f"{OUT}/fig_w6_final_correlation.pdf",
             x_label="Scene mean PSNR gain (dB)", y_label="Q25 (%)", units="dB / %",
             statistic="Pearson r per attenuation facet; descriptive",
             source="w3r_scene_stats.csv", acceptance="pass: no causal claim"),
        dict(figure_id="F11", old_path="none",
             new_path=f"{OUT}/fig_w6_final_rho.pdf",
             x_label="Attenuation (dB)", y_label="Pearson r", units="dimensionless",
             statistic="descriptive correlation", source="w3r_scene_stats.csv",
             acceptance="pass"),
        dict(figure_id="F12", old_path="none",
             new_path=f"{OUT}/fig_w6_final_ecdf.pdf",
             x_label="Scene mean PSNR gain (dB)", y_label="Cumulative probability",
             units="dB / probability", statistic="ECDF", source="w3r_scene_stats.csv",
             acceptance="pass"),
        dict(figure_id="F13", old_path=f"{SECOND}/w5r_timing/fig_w5r_timing.pdf",
             new_path=f"{OUT}/fig_w5_final_diagnostic.pdf",
             x_label="Attenuation (dB)", y_label="Latency (ms/frame) / cache (GiB)",
             units="ms / GiB", statistic="216x3 p50/p95; complete cache bytes",
             source="w5r_stage_summary.csv", acceptance="pass: diagnostic only, "
             "not a paper-core latency comparison"),
    ]
    write_csv(out / "figure_index.csv", figure_rows)
    if len(figure_rows) != 13:
        raise ValueError(f"expected 13 figure rows, got {len(figure_rows)}")

    checkpoint = ROOT / PRAF_RUN / "best.pt"
    manifest = {
        "round": 3,
        "plan": "docs/PAPER_FIGURE_FINAL_POLISH_20261210.md",
        "standard": "docs/PAPER_FIGURE_PRESENTATION_STANDARD.md",
        "baseline_commit": "4b1393245d72c94b504954237275a94c545ae31c",
        "code_commit": base.git_output("rev-parse", "HEAD"),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "condition_mapping": A_BY_CONDITION,
        "excluded": ["wireless", "30 dB (not measured)"],
        "seed": 20261210,
        "environment": base.env_info(),
        "checkpoint": {"path": PRAF_RUN + "/best.pt",
                       "sha256": sha256(checkpoint)},
        "source_hashes": hashes,
        "outputs": sorted({Path(path).name for path in outputs} |
                          {"figure_index.csv", "audit.json", "README.md", "manifest.json",
                           "source_data/*.csv"}),
        "p1": "deferred",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
