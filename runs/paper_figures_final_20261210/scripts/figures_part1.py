r"""Final paper figures, part 1: F-A1 (flow source), F-A2 (main table), F-A3 (density).

Every panel follows docs/PAPER_FIGURE_PRESENTATION_STANDARD.md: physical quantity on
x, response on y, no category-as-continuous, asymmetric scene-level error bars,
statistics stated in the caption/CSV.  Each figure writes a per-point CSV next to
the PNG/PDF so every plotted value is traceable.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROUND1 = Path("runs/paper_figures_20261210")
ROUND2 = Path("runs/paper_figures_revision_20261210")
DATA = Path("runs/paper_figures_final_20261210/data")
FIGS = Path("runs/paper_figures_final_20261210/figures")
RATES = (100, 200, 300, 400, 500)


def write_csv(name: str, rows: list[dict]) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with (DATA / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------- F-A1
def f_a1() -> None:
    rows = list(csv.DictReader((ROUND2 / "A1R/ref_quality.csv").open(encoding="utf-8")))
    by = defaultdict(list)
    distance = defaultdict(list)
    for row in rows:
        rate = int(row["rate"])
        by[(row["mode"], int(row["rate"]), row["kind"])].append(float(row["psnr"]))
        if row["kind"] == "digital" and int(row["slot"]) >= 6 and int(row["duplicated"]) == 0:
            distance[(row["mode"], int(row["distance"]))].append(float(row["psnr"]))

    variants = {}
    for name in ("raw_independent", "raw_digital_derived", "raw_all", "gt_all"):
        payload = json.loads((ROUND2 / f"A1R/praf_{name}.json").read_text(encoding="utf-8"))
        variants[name] = payload

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.7),
                             gridspec_kw={"width_ratios": [1.05, 1.05, 1.0]})
    ax = axes[0]
    for mode, label in (("raw", "Raw flow"), ("sfp", "SFP flow"), ("gt", "GT flow (oracle)")):
        palette = {"raw": "Raw", "sfp": "SFP", "gt": "GT-oracle"}[mode]
        for kind, linestyle, suffix in (("digital", "-", "Key slots"),
                                        ("analog", "--", "analogue slots")):
            values = [float(np.mean(by[(mode, rate, kind)])) for rate in RATES]
            ax.plot(RATES, values, linestyle=linestyle, marker="o", markersize=2.6,
                    color=style.style_of(palette)["color"],
                    label=f"{label}, {suffix}")
    ax.set_xlabel("Pixel rate (kSPS)")
    ax.set_ylabel("Aligned reference PSNR (dB)")
    ax.set_title("(a) Reference quality", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=4.6, ncol=1, handlelength=1.4,
              labelspacing=0.25, borderpad=0.2)

    ax = axes[1]
    distances = sorted({d for (_, d) in distance})
    for mode, label in (("raw", "Raw flow"), ("sfp", "SFP flow"), ("gt", "GT flow")):
        values = [float(np.mean(distance[(mode, d)])) for d in distances]
        ax.plot(distances, values, marker="o", markersize=2.6,
                color=style.style_of({"raw": "Raw", "sfp": "SFP", "gt": "GT-oracle"}[mode])["color"],
                label=label)
    ax.set_xlabel("Temporal distance (frames)")
    ax.set_ylabel("Aligned Key PSNR (dB)")
    ax.set_title("(b) Key slots vs distance", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=5.2, handlelength=1.4, labelspacing=0.25)

    ax = axes[2]
    scopes = [("raw_independent", "Indep.\nKey", "Raw"),
              ("raw_digital_derived", "Digital-\nderived", "Raw"),
              ("raw_all", "All 8", "Raw"),
              ("gt_all", "All 8\nGT oracle", "GT-oracle")]
    labels = [label for _, label, _ in scopes]
    means = [variants[name]["paired_vs_shipped_sfp"]["delta_mean"] for name, _, _ in scopes]
    lower = [m - variants[name]["paired_vs_shipped_sfp"]["ci95"][0]
             for m, (name, _, _) in zip(means, scopes)]
    upper = [variants[name]["paired_vs_shipped_sfp"]["ci95"][1] - m
             for m, (name, _, _) in zip(means, scopes)]
    positions = np.arange(len(scopes))
    for index, ((name, _, palette_name), mean) in enumerate(zip(scopes, means)):
        ax.bar(index, mean, width=0.62, color=style.style_of(palette_name)["color"])
    ax.errorbar(positions, means, yerr=[lower, upper], fmt="none", ecolor="black",
                capsize=2.5, linewidth=0.8)
    ax.axhline(0, color="0.4", linewidth=0.7)
    ax.set_xticks(positions, labels, fontsize=6)
    ax.set_ylabel("PSNR gain vs shipped SFP (dB)")
    ax.set_title("(c) Flow-source swap", loc="left", fontsize=8)
    for index, mean in enumerate(means):
        ax.text(index, mean, f"{mean:+.2f}", ha="center",
                va="bottom" if mean >= 0 else "top", fontsize=5.6)
    fig.tight_layout()
    style.save(fig, FIGS / "F-A1_flow_source")

    points = []
    for (mode, rate, kind), values in sorted(by.items()):
        points.append({"figure": "F-A1a", "mode": mode, "rate_ksps": rate, "slot_kind": kind,
                       "psnr_mean": round(float(np.mean(values)), 4), "n": len(values),
                       "unit": "dB"})
    for (mode, d), values in sorted(distance.items()):
        points.append({"figure": "F-A1b", "mode": mode, "distance_frames": d,
                       "psnr_mean": round(float(np.mean(values)), 4), "n": len(values),
                       "unit": "dB"})
    for (name, label, _), mean in zip(scopes, means):
        paired = variants[name]["paired_vs_shipped_sfp"]
        points.append({"figure": "F-A1c", "scope": name, "delta_mean": mean,
                       "ci_low": paired["ci95"][0], "ci_high": paired["ci95"][1],
                       "win_rate": paired["win_rate"], "n": paired["frames"], "unit": "dB",
                       "stat_unit": "27 scenes, cluster bootstrap"})
    write_csv("F-A1_points.csv", points)


# --------------------------------------------------------------------------- F-A2
def f_a2() -> None:
    gates = list(csv.DictReader((DATA / "a2_gates.csv").open(encoding="utf-8")))
    per_rate = {(row["method"], int(row["rate_ksps"])): row for row in gates
                if row["rate_ksps"] != "all"}
    paired = json.loads((DATA / "a2_summary.json").read_text(encoding="utf-8"))["paired"]
    a2r = json.loads((ROUND2 / "A2R/summary.json").read_text(encoding="utf-8"))
    per_rate_paired = a2r["per_rate_paired"]

    methods = [("Raw", "Raw"), ("SFP12k", "SFP"), ("SFP24k", "SFP"), ("PRAF", "PRAF")]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.4))
    ax = axes[0]
    for method, palette in methods:
        values = [float(per_rate[(method, rate)]["psnr_mean"]) for rate in RATES]
        style_row = style.style_of(palette)
        ax.plot(RATES, values, marker=style_row["marker"], linestyle=style_row["linestyle"],
                color=style_row["color"], markersize=3,
                label={"Raw": "Raw", "SFP12k": "SFP 12k", "SFP24k": "SFP 24k",
                       "PRAF": "PRAF"}[method])
    ax.set_xlabel("Pixel rate (kSPS)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("(a) Absolute PSNR", loc="left")
    ax.legend(frameon=False, fontsize=5.8)

    ax = axes[1]
    for method, palette in methods:
        values = [float(per_rate[(method, rate)]["ssim_mean"]) for rate in RATES]
        style_row = style.style_of(palette)
        ax.plot(RATES, values, marker=style_row["marker"], linestyle=style_row["linestyle"],
                color=style_row["color"], markersize=3)
    ax.set_xlabel("Pixel rate (kSPS)")
    ax.set_ylabel("SSIM")
    ax.set_title("(b) Structural similarity", loc="left")

    ax = axes[2]
    means = [per_rate_paired[str(rate)]["delta_mean"] for rate in RATES]
    lower = [per_rate_paired[str(rate)]["delta_mean"] - per_rate_paired[str(rate)]["ci95"][0]
             for rate in RATES]
    upper = [per_rate_paired[str(rate)]["ci95"][1] - per_rate_paired[str(rate)]["delta_mean"]
             for rate in RATES]
    ax.errorbar(RATES, means, yerr=[lower, upper], marker="o", markersize=3.5, capsize=2.5,
                color=style.style_of("PRAF")["color"], linewidth=1.2)
    ax.axhline(0, color="0.4", linewidth=0.7)
    ax.set_xlabel("Pixel rate (kSPS)")
    ax.set_ylabel("PRAF - matched SFP (dB)")
    ax.set_title("(c) Paired gain, 95% scene CI", loc="left")
    fig.tight_layout()
    style.save(fig, FIGS / "F-A2_main")

    fig, ax = plt.subplots(figsize=(4.0, 2.6))
    for method, palette in (("PRAF", "PRAF"), ("SFP24k", "SFP")):
        values = [float(per_rate[(method, rate)]["Q25_joint_pct"]) for rate in RATES]
        style_row = style.style_of(palette)
        ax.plot(RATES, values, marker=style_row["marker"], linestyle=style_row["linestyle"],
                color=style_row["color"], markersize=3,
                label={"PRAF": "PRAF Q25", "SFP24k": "SFP 24k Q25"}[method])
        values = [float(per_rate[(method, rate)]["Q30_joint_pct"]) for rate in RATES]
        ax.plot(RATES, values, marker=style_row["marker"], linestyle=":", markersize=3,
                color=style_row["color"],
                label={"PRAF": "PRAF Q30", "SFP24k": "SFP 24k Q30"}[method])
    ax.set_xlabel("Pixel rate (kSPS)")
    ax.set_ylabel("Joint gate pass rate (%)")
    ax.set_title("Q25/Q30 = PSNR&SSIM gates", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=5.8, ncol=2)
    fig.tight_layout()
    style.save(fig, FIGS / "F-A2_gates")

    points = []
    for method, _ in methods:
        for rate in RATES:
            row = per_rate[(method, rate)]
            points.append({"figure": "F-A2ab", "method": method, "rate_ksps": rate,
                           "psnr_mean": row["psnr_mean"], "ssim_mean": row["ssim_mean"],
                           "n": row["n"], "unit": "dB / -"})
    for rate in RATES:
        item = per_rate_paired[str(rate)]
        points.append({"figure": "F-A2c", "comparison": "PRAF-SFP24k", "rate_ksps": rate,
                       "delta_mean": item["delta_mean"], "ci_low": item["ci95"][0],
                       "ci_high": item["ci95"][1], "win_rate": item["win_rate"],
                       "n": item["frames"], "unit": "dB",
                       "stat_unit": "27 scenes, cluster bootstrap"})
    for method, _ in (("PRAF", "PRAF"), ("SFP24k", "SFP")):
        for rate in RATES:
            row = per_rate[(method, rate)]
            points.append({"figure": "F-A2gates", "method": method, "rate_ksps": rate,
                           "Q25_pct": row["Q25_joint_pct"], "Q30_pct": row["Q30_joint_pct"],
                           "pure_psnr25_pct": row["psnr_ge_25_pct"], "n": row["n"],
                           "unit": "%"})
    write_csv("F-A2_points.csv", points)


# --------------------------------------------------------------------------- F-A3
def f_a3() -> None:
    reds = list(csv.DictReader((DATA / "a3_reds.csv").open(encoding="utf-8")))
    ratio_of = {"L20": 5, "L10": 10, "L5": 20}
    table = defaultdict(dict)
    for row in reds:
        table[int(row["rate_ksps"])][row["density"]] = float(row["psnr_common_set"])
    matrix = list(csv.DictReader((DATA / "a3_common_matrix.csv").open(encoding="utf-8")))

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.4))
    ax = axes[0]
    for rate in RATES:
        values = [table[rate][density] for density in ("L20", "L10", "L5")]
        ax.plot([5, 10, 20], values, marker="o", markersize=3, label=f"{rate} kSPS")
    mean_values = [float(np.mean([table[rate][density] for rate in RATES]))
                   for density in ("L20", "L10", "L5")]
    ax.plot([5, 10, 20], mean_values, color="black", linewidth=1.6, linestyle="--",
            marker="s", markersize=3, label="mean")
    ax.set_xlabel("Reference-frame ratio (%)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("(a) REDS vs Key density", loc="left")
    ax.legend(frameon=False, fontsize=5.2, ncol=2)

    ax = axes[1]
    densities = ("L20", "L10", "L5")
    grid = np.full((3, 3), np.nan)
    labels = {}
    for row in matrix:
        i, j = densities.index(row["train_density"]), densities.index(row["test_density"])
        grid[i, j] = float(row["fold_equal"])
    masked = np.ma.masked_invalid(grid)
    image = ax.imshow(masked, cmap="viridis")
    ax.set_xticks(range(3), [f"{d}" for d in densities])
    ax.set_yticks(range(3), [f"train {d}" for d in densities])
    for i in range(3):
        for j in range(3):
            if np.isnan(grid[i, j]):
                ax.text(j, i, "not run", ha="center", va="center", color="0.4", fontsize=6)
            else:
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", color="white",
                        fontsize=6.5)
    ax.set_title("(b) Xiph train x test", loc="left")
    fig.colorbar(image, ax=ax, label="PSNR (dB)", fraction=0.046, pad=0.03)

    ax = axes[2]
    per_scene = json.loads((ROUND2 / "A3R/audit.json").read_text(encoding="utf-8"))[
        "xiph"]["l20_density_per_sequence"]
    scenes = sorted(per_scene)
    deltas10 = [per_scene[scene]["L10_minus_L20"] for scene in scenes]
    deltas5 = [per_scene[scene]["L5_minus_L20"] for scene in scenes]
    ax.boxplot([deltas10, deltas5], tick_labels=["to L10 (10%)", "to L5 (20%)"], widths=0.5)
    jitter = np.random.default_rng(0).uniform(-0.08, 0.08, len(scenes))
    ax.scatter(1 + jitter, deltas10, s=6, color=style.style_of("PRAF")["color"], alpha=0.8)
    ax.scatter(2 + jitter, deltas5, s=6, color=style.style_of("PRAF")["color"], alpha=0.8)
    ax.axhline(0, color="0.4", linewidth=0.7)
    ax.set_ylabel("Per-scene delta PSNR (dB)")
    ax.set_title("(c) L20 model, common frames", loc="left")
    fig.tight_layout()
    style.save(fig, FIGS / "F-A3_density")

    points = []
    for rate in RATES:
        for density in ("L20", "L10", "L5"):
            points.append({"figure": "F-A3a", "source": "REDS", "rate_ksps": rate,
                           "reference_ratio_pct": ratio_of[density], "density": density,
                           "psnr_mean": table[rate][density], "n": 2160, "unit": "dB"})
    for density, value in zip(("L20", "L10", "L5"), mean_values):
        points.append({"figure": "F-A3a", "source": "REDS", "rate_ksps": "mean",
                       "reference_ratio_pct": ratio_of[density], "density": density,
                       "psnr_mean": round(value, 4), "n": 10800, "unit": "dB"})
    for row in matrix:
        points.append({"figure": "F-A3b", "source": "Xiph", "train_density": row["train_density"],
                       "test_density": row["test_density"],
                       "fold_equal": float(row["fold_equal"]),
                       "sequence_equal": float(row["sequence_equal"]),
                       "frame_equal": float(row["frame_equal"]), "n": int(row["frames"]),
                       "unit": "dB", "stat_unit": "8 folds equal, 32 scenes"})
    for scene, delta in zip(scenes, deltas10):
        points.append({"figure": "F-A3c", "source": "Xiph", "scene": scene,
                       "comparison": "L10_minus_L20", "delta_db": delta, "unit": "dB"})
    for scene, delta in zip(scenes, deltas5):
        points.append({"figure": "F-A3c", "source": "Xiph", "scene": scene,
                       "comparison": "L5_minus_L20", "delta_db": delta, "unit": "dB"})
    write_csv("F-A3_points.csv", points)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default=None, choices=("A1", "A2", "A3"))
    args = parser.parse_args()
    FIGS.mkdir(parents=True, exist_ok=True)
    style.apply()
    if args.only in (None, "A1"):
        f_a1()
    if args.only in (None, "A2"):
        f_a2()
    if args.only in (None, "A3"):
        f_a3()
    print("part 1 figures done")


if __name__ == "__main__":
    main()
