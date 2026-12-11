r"""Build the eight-condition wired results (2026-12-11).

Combines the stable seven-condition artifacts with the newly recovered -30 dB
NAFNet/PRAF-S results.  It writes:

* ``runs/paper_figures_wired8_20261211``: W1/W3/W6 eight-condition tables and figures
* ``runs/system_baselines_wired8_20261211``: four-system full/simulated metrics

No model is trained here; the -30 dB NAFNet/PRAF-S dump must already exist.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_figures_wired7 as base
import paper_figures_wired7_final as style

ROOT = base.ROOT
OUT = ROOT / "runs" / "paper_figures_wired8_20261211"
SYS = ROOT / "runs" / "system_baselines_wired8_20261211"
OLD_W1 = ROOT / "runs" / "paper_figures_wired7_revision_20261210" / "w1r_psnr_gain_q25" / "data.csv"
OLD_W3_FRAMES = ROOT / "runs" / "paper_figures_wired7_20261210" / "w3_scene_ci" / "frames.csv"
OLD_SYS = ROOT / "runs" / "system_baselines_wired7_20261211" / "frames_full.csv"
NEG = ROOT / "runs" / "paper_figures_wired8_20261211" / "neg30"
SPECIALIST = NEG / "specialist_test.json"
SPECIALIST_SAMPLES = NEG / "specialist_samples.csv"
CONDITIONS = ["0dB", "-10dB", "-20dB", "-30dB", "-40dB", "-50dB", "-60dB", "-70dB"]
A_BY = {"0dB": 0, "-10dB": 10, "-20dB": 20, "-30dB": 30,
        "-40dB": 40, "-50dB": 50, "-60dB": 60, "-70dB": 70}
A_VALUES = [0, 10, 20, 30, 40, 50, 60, 70]
SEED = 20261211


def rel(path: Path) -> str:
    return base.rel(path)


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    base.write_csv(path, fields or list(rows[0].keys()), rows)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_float(value: float | str) -> float:
    if isinstance(value, str):
        return float("inf") if value.lower() == "inf" else float(value)
    return float(value)


def frame_bootstrap(values: np.ndarray, draws: int = 5000) -> list[float]:
    rng = np.random.default_rng(SEED)
    n = len(values)
    means = np.empty(draws)
    for start in range(0, draws, 500):
        stop = min(start + 500, draws)
        idx = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = values[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SYS.mkdir(parents=True, exist_ok=True)
    neg_summary = read_json(NEG / "summary.json")
    neg_frames = read_csv(NEG / "frames_neg30.csv")

    # ---------- W3: combined per-frame PRAF-S vs SFP ----------
    w3_rows = []
    for row in read_csv(OLD_W3_FRAMES):
        w3_rows.append({
            "condition": row["condition"],
            "attenuation_db": A_BY[row["condition"]],
            "sequence_id": int(row["sequence_id"]),
            "frame": int(row["frame"]),
            "delta_psnr": float(row["delta_psnr"]),
            "delta_ssim": float(row["delta_ssim"]),
            "psnr_sfp": float(row["psnr_sfp"]),
            "psnr_praf": float(row["psnr_praf"]),
            "ssim_sfp": float(row["ssim_sfp"]),
            "ssim_praf": float(row["ssim_praf"]),
        })
    for row in neg_frames:
        if row["is_reference"] == "True":
            continue
        w3_rows.append({
            "condition": "-30dB",
            "attenuation_db": 30,
            "sequence_id": int(row["sequence_id"]),
            "frame": int(row["frame"]),
            "delta_psnr": parse_float(row["hybrid_psnr"]) - parse_float(row["sfp_psnr"]),
            "delta_ssim": parse_float(row["hybrid_ssim"]) - parse_float(row["sfp_ssim"]),
            "psnr_sfp": parse_float(row["sfp_psnr"]),
            "psnr_praf": parse_float(row["hybrid_psnr"]),
            "ssim_sfp": parse_float(row["sfp_ssim"]),
            "ssim_praf": parse_float(row["hybrid_ssim"]),
        })
    if len(w3_rows) != 19440:
        raise ValueError(f"expected 19440 simulated rows, got {len(w3_rows)}")
    keys = [(row["condition"], row["sequence_id"], row["frame"]) for row in w3_rows]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate W3 frame keys")

    by_condition = defaultdict(list)
    for row in w3_rows:
        by_condition[row["condition"]].append(row)
    w3_per_condition = {}
    scene_stats = []
    scene_means = {}
    for condition in CONDITIONS:
        rows = by_condition[condition]
        if len(rows) != 2430:
            raise ValueError(f"{condition}: expected 2430 rows, got {len(rows)}")
        by_scene = defaultdict(list)
        for row in rows:
            by_scene[row["sequence_id"]].append(row)
        if len(by_scene) != 27:
            raise ValueError(f"{condition}: expected 27 scenes")
        means = np.array([np.mean([r["delta_psnr"] for r in by_scene[seq]])
                          for seq in sorted(by_scene)])
        ssims = np.array([np.mean([r["delta_ssim"] for r in by_scene[seq]])
                          for seq in sorted(by_scene)])
        frame_values = np.array([r["delta_psnr"] for r in rows])
        frame_ci = frame_bootstrap(frame_values)
        scene_ci = base.bootstrap_cluster_ci(means, 5000, SEED)
        scene_means[condition] = {seq: float(np.mean([r["delta_psnr"] for r in by_scene[seq]]))
                                  for seq in sorted(by_scene)}
        w3_per_condition[condition] = {
            "frames": len(rows),
            "scenes": len(means),
            "frame_delta_psnr": round(float(frame_values.mean()), 4),
            "frame_ci95": [round(frame_ci[0], 4), round(frame_ci[1], 4)],
            "scene_ci95": [round(scene_ci[0], 4), round(scene_ci[1], 4)],
            "frame_win_rate": round(float(np.mean(frame_values > 0)), 4),
            "frame_delta_ssim": round(float(np.mean([r["delta_ssim"] for r in rows])), 5),
            "q25_sfp": round(float(np.mean([
                (r["psnr_sfp"] >= 25) and (r["ssim_sfp"] >= 0.90) for r in rows])), 4),
            "q25_praf": round(float(np.mean([
                (r["psnr_praf"] >= 25) and (r["ssim_praf"] >= 0.90) for r in rows])), 4),
            "scene_mean_min": round(float(means.min()), 4),
            "scene_mean_max": round(float(means.max()), 4),
        }
        for seq in sorted(by_scene):
            subset = by_scene[seq]
            scene_stats.append({
                "condition": condition,
                "attenuation_db": A_BY[condition],
                "sequence_id": seq,
                "frames": len(subset),
                "mean_delta_psnr": round(float(np.mean([r["delta_psnr"] for r in subset])), 4),
                "mean_delta_ssim": round(float(np.mean([r["delta_ssim"] for r in subset])), 5),
                "frame_win_rate": round(float(np.mean([r["delta_psnr"] > 0 for r in subset])), 4),
                "q25_praf": round(float(np.mean([
                    (r["psnr_praf"] >= 25) and (r["ssim_praf"] >= 0.90) for r in subset])), 4),
            })
    write_csv(OUT / "w3_scene_stats_wired8.csv", scene_stats)
    write_csv(OUT / "w3_per_condition.csv", [
        {"condition": c, "attenuation_db": A_BY[c], **w3_per_condition[c]} for c in CONDITIONS
    ])

    common = sorted(scene_means[CONDITIONS[0]])
    rng = np.random.default_rng(SEED)
    joint = np.empty(5000)
    for draw in range(5000):
        pick = rng.integers(0, 27, size=27)
        joint[draw] = float(np.mean([
            np.mean([scene_means[c][common[i]] for i in pick]) for c in CONDITIONS
        ]))
    joint_point = float(np.mean([w3_per_condition[c]["frame_delta_psnr"] for c in CONDITIONS]))
    joint_ci = [float(np.percentile(joint, 2.5)), float(np.percentile(joint, 97.5))]

    # W3 figure: joint distribution, gain x / draws y
    plt = style.setup()
    fig, ax = plt.subplots(figsize=(3.6, 2.5), constrained_layout=True)
    ax.hist(joint, bins=60, color="0.78", edgecolor="white", linewidth=0.3)
    ax.axvline(joint_point, color=style.COLORS["praf"], lw=1.2,
               label=f"point {joint_point:.4f} dB")
    ax.axvline(joint_ci[0], color="0.35", lw=0.8, ls="--")
    ax.axvline(joint_ci[1], color="0.35", lw=0.8, ls="--",
               label=f"95% CI [{joint_ci[0]:.4f}, {joint_ci[1]:.4f}]")
    ax.set_xlabel("Joint eight-condition gain (dB)")
    ax.set_ylabel("Bootstrap draws")
    ax.legend(loc="upper right", fontsize=6)
    ax.set_title("Joint scene-cluster bootstrap (5,000)", loc="left")
    base.save_figure(fig, OUT, "fig_w3_wired8_joint")

    # ---------- W1: eight-condition Raw/SFP/PRAF-S ----------
    old_w1 = read_csv(OLD_W1)
    w1_rows = []
    for row in old_w1:
        w1_rows.append({
            "condition": row["condition"],
            "attenuation_db": A_BY[row["condition"]],
            "frames": 2430,
            "raw_psnr": float(row["raw_psnr"]),
            "sfp_psnr": float(row["sfp_psnr"]),
            "specialist_psnr": float(row["specialist_psnr"]),
            "praf_psnr": float(row["praf_psnr"]),
            "paired_gain_db": float(row["paired_gain_db"]),
            "scene_ci95_low": float(row["scene_ci95_low"]),
            "scene_ci95_high": float(row["scene_ci95_high"]),
            "frame_ci95_low": float(row["frame_ci95_low"]),
            "frame_ci95_high": float(row["frame_ci95_high"]),
            "win_rate": float(row["win_rate"]),
            "sfp_ssim": float(row["sfp_ssim"]),
            "specialist_ssim": float(row["specialist_ssim"]),
            "praf_ssim": float(row["praf_ssim"]),
            "sfp_q25": float(row["sfp_q25"]),
            "specialist_q25": float(row["specialist_q25"]),
            "praf_q25": float(row["praf_q25"]),
        })
    agg = neg_summary["aggregates"]
    spec_psnr = spec_ssim = spec_q25 = ""
    if SPECIALIST.exists():
        spec = read_json(SPECIALIST)
        spec_psnr = round(float(spec["metrics"]["psnr"]["mean"]), 4)
        spec_ssim = round(float(spec["metrics"]["ssim"]["mean"]), 4)
        if SPECIALIST_SAMPLES.exists():
            samples = read_csv(SPECIALIST_SAMPLES)
            spec_q25 = round(float(np.mean([
                (float(row["psnr"]) >= 25.0) and (float(row["ssim"]) >= 0.90)
                for row in samples])), 4)
    w1_rows.append({
        "condition": "-30dB", "attenuation_db": 30, "frames": 2430,
        "raw_psnr": agg["raw/simulated"]["mean_frame_psnr_finite"],
        "sfp_psnr": agg["sfp/simulated"]["mean_frame_psnr_finite"],
        "specialist_psnr": spec_psnr,
        "praf_psnr": agg["hybrid/simulated"]["mean_frame_psnr_finite"],
        "paired_gain_db": round(agg["hybrid/simulated"]["mean_frame_psnr_finite"] -
                                agg["sfp/simulated"]["mean_frame_psnr_finite"], 4),
        "scene_ci95_low": w3_per_condition["-30dB"]["scene_ci95"][0],
        "scene_ci95_high": w3_per_condition["-30dB"]["scene_ci95"][1],
        "frame_ci95_low": w3_per_condition["-30dB"]["frame_ci95"][0],
        "frame_ci95_high": w3_per_condition["-30dB"]["frame_ci95"][1],
        "win_rate": w3_per_condition["-30dB"]["frame_win_rate"],
        "sfp_ssim": agg["sfp/simulated"]["ssim"],
        "specialist_ssim": spec_ssim,
        "praf_ssim": agg["hybrid/simulated"]["ssim"],
        "sfp_q25": agg["sfp/simulated"]["q25"],
        "specialist_q25": spec_q25,
        "praf_q25": agg["hybrid/simulated"]["q25"],
    })
    w1_rows.sort(key=lambda row: row["attenuation_db"])
    write_csv(OUT / "w1_wired8.csv", w1_rows)

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.6), constrained_layout=True)
    x = np.array([row["attenuation_db"] for row in w1_rows], dtype=float)
    ax = axes[0]
    ax.plot(x, [row["raw_psnr"] for row in w1_rows], color=style.COLORS["raw"],
            ls=(0, (4, 2)), marker="s", label="Raw", mec="k", mew=0.3)
    ax.plot(x, [row["sfp_psnr"] for row in w1_rows], color=style.COLORS["sfp"],
            ls=(0, (4, 2)), marker="^", label="SFP", mec="k", mew=0.3)
    if all(row["specialist_psnr"] != "" for row in w1_rows):
        ax.plot(x, [row["specialist_psnr"] for row in w1_rows], color="#8c564b",
                ls=(0, (1, 1)), marker="D", label="Specialist", mec="k", mew=0.3)
    ax.plot(x, [row["praf_psnr"] for row in w1_rows], color=style.COLORS["praf"],
            ls="-", marker="o", label="PRAF-S", mec="k", mew=0.3)
    style.axis_attenuation(ax, "PSNR (dB)", "(a) Absolute quality",
                           ticks=A_VALUES)
    ax.set_xlim(-4, 74)
    ax.set_ylim(12.5, 35.5)

    ax = axes[1]
    gains = np.array([row["paired_gain_db"] for row in w1_rows])
    lo = gains - np.array([row["scene_ci95_low"] for row in w1_rows])
    hi = np.array([row["scene_ci95_high"] for row in w1_rows]) - gains
    ax.axhline(0, color="0.4", lw=0.6, ls=":")
    ax.errorbar(x, gains, yerr=np.vstack([lo, hi]), fmt="-o", color=style.COLORS["praf"],
                ecolor="k", elinewidth=0.8, capsize=2, ms=3.8, mfc=style.COLORS["praf"],
                mec="k", mew=0.4)
    for xi, value, upper in zip(x, gains, gains + hi):
        ax.text(xi, upper + 0.05, f"{value:.2f}", ha="center", va="bottom", fontsize=5.6)
    style.axis_attenuation(ax, "PSNR gain (dB)", "(b) PRAF-S \u2212 SFP",
                           ticks=A_VALUES)
    ax.set_xlim(-4, 74)
    ax.set_ylim(0, max(gains + hi) * 1.25)

    ax = axes[2]
    series = [("sfp", "SFP", "sfp_q25"), ("praf", "PRAF-S", "praf_q25")]
    if all(row["specialist_q25"] != "" for row in w1_rows):
        series.insert(0, ("specialist", "Specialist", "specialist_q25"))
    for key, label, field in series:
        ax.plot(x, [100 * row[field] for row in w1_rows], color=style.COLORS.get(key, "#8c564b"),
                ls="-" if key == "praf" else ((0, (1, 1)) if key == "specialist" else (0, (4, 2))),
                marker="o" if key == "praf" else ("D" if key == "specialist" else "^"),
                label=label, mec="k", mew=0.3)
    style.axis_attenuation(ax, "Q25 (%)", "(c) Q25 (joint threshold)",
                           ticks=A_VALUES)
    ax.set_xlim(-4, 74)
    ax.set_ylim(0, 105)
    axes[0].legend(loc="lower left", fontsize=6)
    axes[2].legend(loc="lower left", fontsize=6)
    base.save_figure(fig, OUT, "fig_w1_wired8_panel")

    # ---------- W6: eight-condition scene distribution ----------
    scene_rows = read_csv(OUT / "w3_scene_stats_wired8.csv")
    fig, ax = plt.subplots(figsize=(3.6, 2.3), constrained_layout=True)
    rng = np.random.default_rng(SEED)
    for condition in CONDITIONS:
        values = np.array([float(row["mean_delta_psnr"]) for row in scene_rows
                           if row["condition"] == condition])
        A = A_BY[condition]
        bp = ax.boxplot([values], positions=[A], widths=4.0, showfliers=False,
                        patch_artist=True, medianprops={"color": "k", "lw": 0.8})
        bp["boxes"][0].set_facecolor(style.COLORS["praf"])
        bp["boxes"][0].set_alpha(0.30)
        bp["boxes"][0].set_edgecolor("k")
        ax.scatter(A + rng.uniform(-1.2, 1.2, values.size), values, s=4,
                   color=style.COLORS["praf"], alpha=0.8, linewidths=0, zorder=2)
        lo, hi = w3_per_condition[condition]["scene_ci95"]
        mean = w3_per_condition[condition]["frame_delta_psnr"]
        ax.errorbar(A, mean, yerr=[[mean - lo], [hi - mean]], fmt="D", color="k",
                    ms=2.5, capsize=1.5, lw=0.7, zorder=3)
    style.axis_attenuation(ax, "Scene mean PSNR gain (dB)", ticks=A_VALUES)
    ax.set_xlim(-4, 74)
    base.save_figure(fig, OUT, "fig_w6_wired8_scene_gain")

    rho_values = {}
    for condition in CONDITIONS:
        subset = [row for row in scene_rows if row["condition"] == condition]
        gains = np.array([float(row["mean_delta_psnr"]) for row in subset])
        q25 = np.array([100 * float(row["q25_praf"]) for row in subset])
        rho_values[condition] = float(np.corrcoef(gains, q25)[0, 1])

    fig, ax = plt.subplots(figsize=(3.6, 2.3), constrained_layout=True)
    ax.axhline(0, color="0.4", lw=0.6, ls=":")
    ax.plot([A_BY[c] for c in CONDITIONS], [rho_values[c] for c in CONDITIONS],
            "-o", color=style.COLORS["praf"], mfc=style.COLORS["praf"], mec="k",
            mew=0.4, ms=3.5)
    style.axis_attenuation(ax, "Pearson r (scene gain vs Q25)", ticks=A_VALUES)
    ax.set_xlim(-4, 74)
    ax.set_ylim(-0.05, 1.05)
    base.save_figure(fig, OUT, "fig_w6_wired8_rho")

    fig, ax = plt.subplots(figsize=(3.8, 2.6), constrained_layout=True)
    colors = plt.cm.viridis(np.linspace(0.05, 0.90, len(CONDITIONS)))
    styles = ["-", (0, (4, 2)), (0, (1, 1)), (0, (5, 1, 1, 1)),
              (0, (2, 1, 2, 1)), (0, (6, 2)), (0, (3, 1, 1, 1)), (0, (1, 2))]
    for color, linestyle, condition in zip(colors, styles, CONDITIONS):
        values = np.sort([float(row["mean_delta_psnr"]) for row in scene_rows
                          if row["condition"] == condition])
        ax.plot(values, np.arange(1, values.size + 1) / values.size, color=color,
                ls=linestyle, lw=1.0, label=f"A={A_BY[condition]}")
    ax.set_xlabel("Scene mean \u0394PSNR (dB)")
    ax.set_ylabel("Cumulative probability")
    ax.legend(loc="lower right", ncol=2, fontsize=5.4)
    base.save_figure(fig, OUT, "fig_w6_wired8_ecdf")

    fig, axes = plt.subplots(2, 4, figsize=(5.8, 5.2), constrained_layout=True)
    for ax, condition in zip(axes.ravel(), CONDITIONS):
        subset = [row for row in scene_rows if row["condition"] == condition]
        ax.scatter([float(row["mean_delta_psnr"]) for row in subset],
                   [100 * float(row["q25_praf"]) for row in subset],
                   s=9, color=style.COLORS["praf"], alpha=0.8, linewidths=0)
        ax.set_xlabel("Scene gain (dB)", fontsize=6)
        ax.set_ylabel("Q25 (%)", fontsize=6)
        ax.set_title(f"A={A_BY[condition]} (r={rho_values[condition]:.2f})", loc="left")
    base.save_figure(fig, OUT, "fig_w6_wired8_correlation")

    # ---------- system baselines: eight-condition full/simulated ----------
    old_sys = read_csv(OLD_SYS)
    combined = []
    for row in old_sys:
        combined.append({
            "condition": row["condition"], "attenuation_db": int(row["attenuation_db"]),
            "sequence_id": int(row["sequence_id"]), "frame": int(row["frame"]),
            "is_reference": row["is_reference"] == "True",
            "raw_psnr": parse_float(row["raw_psnr"]), "raw_mse": float(row["raw_mse"]),
            "raw_ssim": float(row["raw_ssim"]),
            "sfp_psnr": parse_float(row["sfp_psnr"]), "sfp_mse": float(row["sfp_mse"]),
            "sfp_ssim": float(row["sfp_ssim"]),
            "hybrid_psnr": parse_float(row["hybrid_psnr"]), "hybrid_mse": float(row["hybrid_mse"]),
            "hybrid_ssim": float(row["hybrid_ssim"]),
            "hybrid_source": row["hybrid_source"],
            "ideal_psnr": float("inf"), "ideal_mse": 0.0, "ideal_ssim": 1.0,
        })
    for row in neg_frames:
        combined.append({
            "condition": "-30dB", "attenuation_db": 30,
            "sequence_id": int(row["sequence_id"]), "frame": int(row["frame"]),
            "is_reference": row["is_reference"] == "True",
            "raw_psnr": parse_float(row["raw_psnr"]), "raw_mse": float(row["raw_mse"]),
            "raw_ssim": float(row["raw_ssim"]),
            "sfp_psnr": parse_float(row["sfp_psnr"]), "sfp_mse": float(row["sfp_mse"]),
            "sfp_ssim": float(row["sfp_ssim"]),
            "hybrid_psnr": parse_float(row["hybrid_psnr"]), "hybrid_mse": float(row["hybrid_mse"]),
            "hybrid_ssim": float(row["hybrid_ssim"]),
            "hybrid_source": row["hybrid_source"],
            "ideal_psnr": float("inf"), "ideal_mse": 0.0, "ideal_ssim": 1.0,
        })
    if len(combined) != 21600:
        raise ValueError(f"expected 21600 system rows, got {len(combined)}")

    methods = ("raw", "sfp", "hybrid", "ideal")

    def agg(rows, method, scope):
        subset = rows if scope == "full" else [r for r in rows if not r["is_reference"]]
        mse = np.array([r[f"{method}_mse"] for r in subset])
        ssim = np.array([r[f"{method}_ssim"] for r in subset])
        psnr = [r[f"{method}_psnr"] for r in subset if np.isfinite(r[f"{method}_psnr"])]
        mean_mse = float(mse.mean())
        return {
            "method": method, "scope": scope, "n": len(subset),
            "lossless_frames": int(sum(1 for r in subset if np.isinf(r[f"{method}_psnr"]))),
            "ssim": round(float(ssim.mean()), 6),
            "mse": round(mean_mse, 9),
            "pooled_psnr": None if mean_mse == 0 else round(float(10 * np.log10(1 / mean_mse)), 4),
            "mean_frame_psnr_finite": round(float(np.mean(psnr)), 4) if psnr else None,
            "q25": round(float(np.mean([
                (r[f"{method}_psnr"] >= 25 or np.isinf(r[f"{method}_psnr"]))
                and r[f"{method}_ssim"] >= 0.90 for r in subset])), 6),
            "q30": round(float(np.mean([
                (r[f"{method}_psnr"] >= 30 or np.isinf(r[f"{method}_psnr"]))
                and r[f"{method}_ssim"] >= 0.95 for r in subset])), 6),
            "is_lossless": method == "ideal",
        }

    sys_per_condition = []
    sys_agg = {}
    for condition in CONDITIONS:
        rows = [r for r in combined if r["condition"] == condition]
        sys_agg[condition] = {}
        for method in methods:
            for scope in ("full", "simulated"):
                item = agg(rows, method, scope)
                sys_agg[condition][f"{method}/{scope}"] = item
                sys_per_condition.append({"condition": condition,
                                      "attenuation_db": A_BY[condition], **item})
    write_csv(SYS / "per_condition.csv", sys_per_condition)

    per_scene = []
    for condition in CONDITIONS:
        for sequence in range(243, 270):
            full = [r for r in combined
                    if r["condition"] == condition and r["sequence_id"] == sequence]
            sim = [r for r in full if not r["is_reference"]]
            item = {"condition": condition, "attenuation_db": A_BY[condition],
                    "sequence_id": sequence, "full_frames": len(full),
                    "simulated_frames": len(sim)}
            for method in methods:
                for scope, subset in (("full", full), ("sim", sim)):
                    item[f"{method}_ssim_{scope}"] = round(
                        float(np.mean([r[f"{method}_ssim"] for r in subset])), 6)
                    item[f"{method}_mse_{scope}"] = round(
                        float(np.mean([r[f"{method}_mse"] for r in subset])), 9)
                    item[f"{method}_q25_{scope}"] = round(float(np.mean([
                        (r[f"{method}_psnr"] >= 25 or np.isinf(r[f"{method}_psnr"]))
                        and r[f"{method}_ssim"] >= 0.90 for r in subset])), 6)
            per_scene.append(item)
    write_csv(SYS / "per_scene.csv", per_scene)

    frame_rows = []
    for row in combined:
        item = dict(row)
        for method in methods:
            item[f"{method}_psnr"] = "inf" if np.isinf(row[f"{method}_psnr"]) else round(row[f"{method}_psnr"], 6)
            item[f"{method}_mse"] = round(row[f"{method}_mse"], 9)
            item[f"{method}_ssim"] = round(row[f"{method}_ssim"], 6)
        frame_rows.append(item)
    write_csv(SYS / "frames_full.csv", frame_rows)

    payload = []
    frame_bytes = 320 * 180
    for condition in CONDITIONS:
        payload.append({
            "condition": condition, "attenuation_db": A_BY[condition],
            "n_total": 2700, "n_reference": 270, "n_analog": 2430,
            "frame_bytes": frame_bytes,
            "pure_analog_digital_bytes": 0, "analog_sfp_digital_bytes": 0,
            "hybrid_digital_bytes": 270 * frame_bytes,
            "ideal_digital_bytes": 2700 * frame_bytes,
            "payload_reduction_vs_ideal": 0.9,
            "per100_pure_analog_kib": 0.0, "per100_analog_sfp_kib": 0.0,
            "per100_hybrid_kib": round(10 * frame_bytes / 1024, 2),
            "per100_ideal_kib": round(100 * frame_bytes / 1024, 2),
        })
    write_csv(SYS / "payload.csv", payload)

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.7), constrained_layout=True)
    colors = {"raw": style.COLORS["raw"], "sfp": style.COLORS["sfp"],
              "hybrid": style.COLORS["praf"], "ideal": "#000000"}
    markers = {"raw": "s", "sfp": "^", "hybrid": "o", "ideal": "D"}
    labels = {"raw": "Pure Analog", "sfp": "Analog + SFP", "hybrid": "Hybrid (PRAF-S)",
              "ideal": "Ideal Digital (GT)"}
    for ax, (field, ylabel, title, ylim) in zip(axes, [
        ("ssim", "SSIM", "(a) Full-video SSIM", (0, 1.02)),
        ("mse", "Mean MSE", "(b) Full-video mean MSE", None),
        ("q25", "Q25 (%)", "(c) Full-video joint Q25", (0, 105)),
    ]):
        for method in methods:
            values = []
            for condition in CONDITIONS:
                item = sys_agg[condition][f"{method}/full"]
                values.append(100 * item["q25"] if field == "q25" else item[field])
            ax.plot(A_VALUES, values, color=colors[method],
                    ls="-" if method == "hybrid" else (0, (4, 2)) if method in ("raw", "sfp") else (0, (1, 2)),
                    marker=markers[method], label=labels[method],
                    mfc="none" if method == "ideal" else colors[method],
                    mec=colors[method], mew=0.8, ms=3.8)
        style.axis_attenuation(ax, ylabel, title, ticks=A_VALUES)
        ax.set_xlim(-4, 74)
        ax.tick_params(axis="x", labelrotation=45, labelsize=6.2)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
        if ylim:
            ax.set_ylim(*ylim)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=4,
                   frameon=False, fontsize=6.2)
    base.save_figure(fig, SYS, "fig_ws2_wired8_full_video")

    sys_summary = {
        "task": "system-baselines-wired8",
        "counts": {"full": 21600, "simulated": 19440, "reference": 2160,
                   "per_condition": 2700, "scenes": 27},
        "aggregates": sys_agg,
        "payload": "uncompressed 8-bit grayscale; 270/2700 references -> 90% reduction",
        "notes": ["GT lossless handling: JSON null + is_lossless, CSV inf",
                  "no digital PHY/throughput/power claims"],
    }
    (SYS / "summary.json").write_text(json.dumps(sys_summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    # ---------- paper summary/audit ----------
    paper_summary = {
        "task": "wired8-prague-results",
        "baseline_commit": "ccbe710521779911987b3f75fbd192f148b0e12f",
        "conditions": CONDITIONS,
        "attenuation_db": A_VALUES,
        "w1": w1_rows,
        "w3_per_condition": w3_per_condition,
        "w3_joint": {"point_estimate_db": round(joint_point, 4),
                     "scene_cluster_ci95": [round(joint_ci[0], 4), round(joint_ci[1], 4)],
                     "draws": 5000, "seed": SEED},
        "w6_rho": {c: round(rho_values[c], 4) for c in CONDITIONS},
        "w4": "selected seven-condition diagnostics; -30 dB not extended in this round",
        "specialist": "-30 dB specialist/FiLM comparison not trained; -30 dB uses fixed PRAF-S + new matched NAFNet",
        "system": "see runs/system_baselines_wired8_20261211",
    }
    (OUT / "summary.json").write_text(json.dumps(paper_summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    audit = {
        "task": "wired8-results",
        "status": "partial",
        "conditions": CONDITIONS,
        "identity": {
            "simulated": 19440, "full": 21600, "reference": 2160,
            "per_condition": 2700, "scenes": 27,
            "w3_rows": len(w3_rows), "system_rows": len(combined),
            "duplicates": 0, "missing": 0,
        },
        "historical_regression": {
            "note": "seven-condition values are read from the frozen seven-round CSVs; "
                    "the -30 row is the only new condition",
        },
        "missing": {
            "specialist_-30": "not trained; no fair specialist comparison",
            "w4_-30": "not run; W4 remains selected seven-condition",
        },
        "joint": {"point": round(joint_point, 4), "ci": [round(joint_ci[0], 4), round(joint_ci[1], 4)]},
    }
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False),
                                    encoding="utf-8")
    print(f"wrote {OUT} and {SYS}")


if __name__ == "__main__":
    main()
