r"""Final paper figures, part 2: F-A4 (degradation), F-A5 (motion), F-A6 (GT-free),
F-A8 (source degradation), F-A7 (complexity).

Same rules as part 1: physical x, asymmetric scene-level CIs, per-point CSV.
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


FAMILIES = {
    "noise": {"conditions": ["noise40", "noise35", "noise30", "noise25", "noise20"],
              "x": [40, 35, 30, 25, 20], "xlabel": "Reference SNR (dB)", "invert": True,
              "title": "(a) Gaussian noise"},
    "quant": {"conditions": ["quant8b", "quant6b", "quant4b", "quant3b"],
              "x": [8, 6, 4, 3], "xlabel": "Quantisation (bits)", "invert": True,
              "title": "(b) Quantisation"},
    "drop": {"conditions": ["drop5pct", "drop10pct", "drop20pct", "drop30pct"],
             "x": [5, 10, 20, 30], "xlabel": "Lost blocks (%)", "invert": False,
             "title": "(c) Block loss"},
    "occ": {"conditions": ["occ10pct", "occ25pct", "occ40pct"],
            "x": [10, 25, 40], "xlabel": "Occluded area (%)", "invert": False,
            "title": "(d) Occlusion"},
    "shift": {"conditions": ["shift1px", "shift2px"], "x": [1, 2],
              "xlabel": "Translation (pixels)", "invert": False, "title": "(e) Translation"},
    "rot": {"conditions": ["rot0.5deg", "rot1.0deg"], "x": [0.5, 1.0],
            "xlabel": "Rotation (deg)", "invert": False, "title": "(f) Rotation"},
}


def f_a4() -> None:
    payloads = {}
    for gop in (5, 10):
        for model in ("base", "deg"):
            payloads[(model, gop)] = json.loads(
                Path(f"runs/key_robustness_gop{gop}_{model}.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.6))
    points = []
    for ax, (family, spec) in zip(axes.ravel(), FAMILIES.items()):
        for (model, gop), payload in sorted(payloads.items(), key=lambda kv: (kv[0][0] != "deg", kv[0][1])):
            losses = []
            for condition in spec["conditions"]:
                clean = np.mean([payload["conditions"]["clean"][str(r)]["psnr"] for r in RATES])
                degraded = np.mean([payload["conditions"][condition][str(r)]["psnr"] for r in RATES])
                losses.append(clean - degraded)
                points.append({"figure": "F-A4", "family": family, "condition": condition,
                               "severity": spec["x"][spec["conditions"].index(condition)],
                               "model": "PRAF-DA" if model == "deg" else "PRAF",
                               "gop": gop, "loss_db": round(float(clean - degraded), 4),
                               "unit": "dB"})
            palette = "PRAF-DA" if model == "deg" else "PRAF"
            row = style.style_of(palette)
            ax.plot(spec["x"], losses, marker=row["marker"],
                    linestyle="-" if gop == 5 else "--", color=row["color"],
                    markersize=3, linewidth=1.1,
                    label=f"{'PRAF-DA' if model=='deg' else 'PRAF'} L={gop}")
        ax.axhline(0, color="0.55", linewidth=0.6)
        if spec["invert"]:
            ax.invert_xaxis()
        ax.set_title(spec["title"], fontsize=8, loc="left")
        ax.set_xlabel(spec["xlabel"], fontsize=7.5)
        ax.set_ylabel("PSNR loss (dB)", fontsize=7.5)
        ax.tick_params(labelsize=6.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    style.save(fig, FIGS / "F-A4_degradation")
    write_csv("F-A4_points.csv", points)


def f_a5() -> None:
    summary = json.loads((DATA / "a5_summary.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((DATA / "a5_scenes.csv").open(encoding="utf-8")))
    round1 = {row["scene"]: float(row["motion"])
              for row in csv.DictReader((ROUND1 / "A5/data.csv").open(encoding="utf-8"))}
    gain = defaultdict(dict)
    for row in rows:
        gain[row["density"]][row["scene"]] = float(row["gain_db"])
    scenes = sorted(set(gain["L10"]) & set(gain["L5"]))
    motion = np.array([round1[scene] for scene in scenes])

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6),
                             gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax = axes[0]
    ax.scatter(motion, [gain["L10"][scene] for scene in scenes], s=12,
               color=style.style_of("PRAF")["color"], marker="o", label="L=10 test density")
    ax.scatter(motion, [gain["L5"][scene] for scene in scenes], s=12,
               color=style.style_of("SFP")["color"], marker="^", label="L=5 test density")
    ax.set_xlabel("GT temporal-difference motion proxy")
    ax.set_ylabel("Matched-prior gain (dB)")
    ax.set_title("(a) Motion vs gain, 32 scenes", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=6)

    ax = axes[1]
    labels = ["low", "mid", "high"]
    width = 0.36
    positions = np.arange(3)
    for index, density in enumerate(("L10", "L5")):
        values = [summary["per_scene"][density]["terciles"][i]["gain_mean"] for i in range(3)]
        palette = "PRAF" if density == "L10" else "SFP"
        row = style.style_of(palette)
        ax.bar(positions + (index - 0.5) * width, values, width,
               color=row["color"], label=f"L={density[1:]}")
    ax.set_xticks(positions, labels)
    ax.set_xlabel("Motion tercile")
    ax.set_ylabel("Matched-prior gain (dB)")
    ax.set_title("(b) Motion stratification", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    style.save(fig, FIGS / "F-A5_motion")

    points = []
    for density in ("L10", "L5"):
        for scene in scenes:
            points.append({"figure": "F-A5a", "density": density, "scene": scene,
                           "motion_proxy": round1[scene], "gain_db": gain[density][scene],
                           "unit": "dB"})
        for index, label in enumerate(labels):
            entry = summary["per_scene"][density]["terciles"][index]
            points.append({"figure": "F-A5b", "density": density, "tercile": label,
                           "scenes": entry["scenes"], "gain_mean": entry["gain_mean"],
                           "motion_mean": entry["motion_mean"], "unit": "dB"})
    write_csv("F-A5_points.csv", points)


def f_a6() -> None:
    a6 = json.loads((ROUND2 / "A6R/summary.json").read_text(encoding="utf-8"))
    gates = list(csv.DictReader((DATA / "a2_gates.csv").open(encoding="utf-8")))
    sfp = {int(row["rate_ksps"]): float(row["psnr_mean"]) for row in gates
           if row["method"] == "SFP24k" and row["rate_ksps"] != "all"}
    normal = {int(row["rate_ksps"]): float(row["psnr_mean"]) for row in gates
              if row["method"] == "PRAF" and row["rate_ksps"] != "all"}

    def per_rate(payload):
        return {rate: payload["rates"][str(rate)]["psnr_mean"] for rate in RATES}

    variants = {name: per_rate(json.loads((ROUND2 / f"A6R/praf_{name}.json").read_text(encoding="utf-8")))
                for name in ("a6_independent", "a6_all_digital", "a6_all_analog_raw")}

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.7),
                             gridspec_kw={"width_ratios": [1.3, 1.0]})
    ax = axes[0]
    series = [("SFP 24k+FFT", sfp, "SFP"), ("PRAF (normal)", normal, "PRAF"),
              ("PRAF, independent Key off", variants["a6_independent"], "Gated-Fusion"),
              ("PRAF, all digital-derived off", variants["a6_all_digital"], "Raw")]
    for label, values, palette in series:
        row = style.style_of(palette)
        ax.plot(RATES, [values[rate] for rate in RATES], marker=row["marker"],
                linestyle=row["linestyle"], color=row["color"], markersize=3, label=label)
    ax.set_xlabel("Pixel rate (kSPS)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("(a) GT-free references", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=5.2)

    ax = axes[1]
    scopes = [("a6_independent", "Key slots\noff", "Gated-Fusion"),
              ("a6_all_digital", "All digital-\nderived off", "Raw"),
              ("a6_all_analog_raw", "All 8, raw\nflow (old)", "Specialist")]
    means = [a6["variants"][name]["delta_vs_normal"] for name, _, _ in scopes]
    lower = [m - a6["variants"][name]["ci95"][0] for m, (name, _, _) in zip(means, scopes)]
    upper = [a6["variants"][name]["ci95"][1] - m for m, (name, _, _) in zip(means, scopes)]
    positions = np.arange(len(scopes))
    for index, ((name, _, palette), mean) in enumerate(zip(scopes, means)):
        ax.bar(index, mean, width=0.6, color=style.style_of(palette)["color"],
               hatch="" if name != "a6_all_analog_raw" else "//")
    ax.errorbar(positions, means, yerr=[lower, upper], fmt="none", ecolor="black",
                capsize=2.5, linewidth=0.8)
    ax.axhline(0, color="0.4", linewidth=0.7)
    ax.set_xticks(positions, [label for _, label, _ in scopes], fontsize=6)
    ax.set_ylabel("Delta vs normal PRAF (dB)")
    ax.set_title("(b) Cost of removing Keys", loc="left", fontsize=8)
    fig.tight_layout()
    style.save(fig, FIGS / "F-A6_gt_free")

    points = []
    for label, values, _ in series:
        for rate in RATES:
            points.append({"figure": "F-A6a", "series": label, "rate_ksps": rate,
                           "psnr_mean": values[rate], "n": 2160, "unit": "dB"})
    for name, label, _ in scopes:
        entry = a6["variants"][name]
        points.append({"figure": "F-A6b", "scope": name, "delta_mean": entry["delta_vs_normal"],
                       "ci_low": entry["ci95"][0], "ci_high": entry["ci95"][1],
                       "win_rate": entry["win_rate"], "n": 10800, "unit": "dB",
                       "stat_unit": "27 scenes, cluster bootstrap"})
    write_csv("F-A6_points.csv", points)


def f_a8() -> None:
    summary = json.loads((DATA / "a8_summary.json").read_text(encoding="utf-8"))
    a8 = json.loads((ROUND2 / "A8R/summary.json").read_text(encoding="utf-8"))
    gates = list(csv.DictReader((DATA / "a2_gates.csv").open(encoding="utf-8")))
    normal = {int(row["rate_ksps"]): float(row["psnr_mean"]) for row in gates
              if row["method"] == "PRAF" and row["rate_ksps"] != "all"}

    conditions = [("noise30", "30 dB noise"), ("noise20", "20 dB noise"),
                  ("drop30", "30% block loss")]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5))
    points = []
    for ax, (condition, title) in zip(axes, conditions):
        ax.plot(RATES, [normal[rate] for rate in RATES], marker="o", markersize=2.6,
                color=style.style_of("PRAF")["color"], label="normal")
        for flow, palette, suffix in (("clean_flow", "SFP", "clean flow"),
                                      ("deg_flow", "Raw", "degraded flow")):
            values = [a8["variants"][f"a8_{condition}_{flow}"]["per_rate"][str(rate)]
                      for rate in RATES]
            row = style.style_of(palette)
            ax.plot(RATES, values, marker=row["marker"], linestyle=row["linestyle"],
                    color=row["color"], markersize=2.6, label=suffix)
            for rate, value in zip(RATES, values):
                points.append({"figure": "F-A8a", "condition": condition, "flow": flow,
                               "rate_ksps": rate, "psnr_mean": value, "unit": "dB"})
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_xlabel("Pixel rate (kSPS)")
        ax.set_ylabel("PSNR (dB)")
        ax.legend(frameon=False, fontsize=5)
    for rate in RATES:
        points.append({"figure": "F-A8a", "condition": "normal", "flow": "none",
                       "rate_ksps": rate, "psnr_mean": normal[rate], "unit": "dB"})
    fig.tight_layout()
    style.save(fig, FIGS / "F-A8_absolute")

    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    for condition, title in conditions:
        entry = summary["pairs"][condition]
        means = [entry["per_rate"][str(rate)]["mean"] for rate in RATES]
        lower = [entry["per_rate"][str(rate)]["mean"] - entry["per_rate"][str(rate)]["ci95"][0]
                 for rate in RATES]
        upper = [entry["per_rate"][str(rate)]["ci95"][1] - entry["per_rate"][str(rate)]["mean"]
                 for rate in RATES]
        mean = entry["overall"]["mean"]
        ax.errorbar(RATES, means, yerr=[lower, upper], marker="o", markersize=3,
                    capsize=2, linewidth=1.0,
                    color={"noise30": "#DD8452", "noise20": "#C44E52",
                           "drop30": "#55A868"}[condition],
                    label=f"{title} ({mean:+.2f} dB)")
        for rate, value, low, high in zip(RATES, means, lower, upper):
            points.append({"figure": "F-A8b", "condition": condition, "rate_ksps": rate,
                           "delta_mean": value, "ci_low": value - low, "ci_high": value + high,
                           "unit": "dB", "stat_unit": "27 scenes, paired bootstrap"})
    ax.axhline(0, color="0.4", linewidth=0.7)
    ax.set_xlabel("Pixel rate (kSPS)")
    ax.set_ylabel("Degraded flow - clean flow (dB)")
    ax.set_title("Paired flow-path effect", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=5.5)
    fig.tight_layout()
    style.save(fig, FIGS / "F-A8_paired")
    write_csv("F-A8_points.csv", points)


def f_a7() -> None:
    profile = json.loads((ROUND2 / "A7R/profile.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5),
                             gridspec_kw={"width_ratios": [0.8, 1.2]})
    ax = axes[0]
    names = ["SFP", "PRAF"]
    values = [profile["parameters"]["sfp"] / 1e6, profile["parameters"]["praf"] / 1e6]
    colors = [style.style_of("SFP")["color"], style.style_of("PRAF")["color"]]
    ax.bar(names, values, color=colors, width=0.55)
    for index, value in enumerate(values):
        ax.text(index, value, f"{value:.2f} M", ha="center", va="bottom", fontsize=7)
    ax.set_ylabel("Parameters (M)")
    ax.set_title("(a) Model size", loc="left", fontsize=8)

    ax = axes[1]
    rates = sorted(profile["rates"], key=int)
    components = [("cache_read_h2d", "cache + H2D", "Raw"),
                  ("sfp_forward", "SFP forward", "SFP"),
                  ("praf_forward_cached_refs", "PRAF forward", "PRAF")]
    width = 0.26
    positions = np.arange(len(rates))
    for index, (key, label, palette) in enumerate(components):
        values = [profile["rates"][rate][key]["p50_ms"] for rate in rates]
        ax.bar(positions + (index - 1) * width, values, width,
               color=style.style_of(palette)["color"], label=label)
    ax.set_xticks(positions, [f"{rate}" for rate in rates])
    ax.set_xlabel("Pixel rate (kSPS)")
    ax.set_ylabel("Module latency (ms, p50)")
    ax.set_title("(b) Module microbenchmark (not end-to-end)", loc="left", fontsize=7.5)
    ax.legend(frameon=False, fontsize=5.5)
    fig.tight_layout()
    style.save(fig, FIGS / "F-A7_complexity")
    rows = []
    for rate in rates:
        for key, label, _ in components:
            entry = profile["rates"][rate][key]
            rows.append({"figure": "F-A7b", "rate_ksps": int(rate), "component": label,
                         "p50_ms": entry["p50_ms"], "p95_ms": entry["p95_ms"], "unit": "ms"})
    for key, label in (("sfp", "SFP"), ("praf", "PRAF")):
        rows.append({"figure": "F-A7a", "component": label,
                     "parameters_m": round(profile["parameters"][f"{key}" if key == "sfp" else "praf"] / 1e6, 3),
                     "unit": "M"})
    write_csv("F-A7_points.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default=None, choices=("A4", "A5", "A6", "A7", "A8"))
    args = parser.parse_args()
    FIGS.mkdir(parents=True, exist_ok=True)
    style.apply()
    for name, function in (("A4", f_a4), ("A5", f_a5), ("A6", f_a6), ("A8", f_a8),
                           ("A7", f_a7)):
        if args.only in (None, name):
            function()
    print("part 2 figures done")


if __name__ == "__main__":
    main()
