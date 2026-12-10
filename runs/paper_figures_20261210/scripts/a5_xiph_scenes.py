r"""A5: Xiph per-scene distribution, density deltas and motion stratification.

Plan: docs/PAPER_FIGURE_EXPERIMENT_PLAN.md, task A5.
Reuses the 8-fold cross-validation artefacts (runs/xiph_cv_paired.json and
runs/xiph_cv_density_paired.json) and adds one cheap content metric that is not
in those JSONs: a GT temporal-difference motion proxy per scene, computed from
data/xiph_cache/clean.npy (sampled consecutive pairs, 0-255 scale).

No model is run. Outputs:
    data.csv      one row per scene: motion, priors, four densities, gains
    summary.json  motion rank correlation, tercile means, topology checks
    figures/xiph_scenes.{png,pdf}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HIGHLIGHT = {"football_cif", "bus_cif", "news_cif"}


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1, dtype=float)
    # average ties
    sorted_values = values[order]
    start = 0
    for index in range(1, len(values) + 1):
        if index == len(values) or sorted_values[index] != sorted_values[start]:
            if index - start > 1:
                ranks[order[start:index]] = ranks[order[start:index]].mean()
            start = index
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = rankdata(x) - (len(x) + 1) / 2, rankdata(y) - (len(y) + 1) / 2
    return float((rx * ry).sum() / np.sqrt((rx * rx).sum() * (ry * ry).sum()))


def motion_proxy(clean, scenes: list[dict], step: int = 3) -> dict[str, dict]:
    out = {}
    for scene in scenes:
        start, length = int(scene["offset"]), int(scene["length"])
        pairs, values = 0, []
        previous = np.asarray(clean[start], dtype=np.float32)
        for frame in range(1, length, step):
            current = np.asarray(clean[start + frame], dtype=np.float32)
            values.append(float(np.abs(current - previous).mean()))
            previous = current
            pairs += 1
        out[scene["name"]] = {
            "motion": float(np.mean(values)) if values else 0.0,
            "motion_pairs": pairs,
            "frames": length,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--cache", default="data/xiph_cache")
    parser.add_argument("--out", default="paper_out/20261210/A5")
    parser.add_argument("--motion-step", type=int, default=3)
    args = parser.parse_args()
    runs, cache, out = Path(args.runs), Path(args.cache), Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    paired = json.loads((runs / "xiph_cv_paired.json").read_text(encoding="utf-8"))
    density = json.loads((runs / "xiph_cv_density_paired.json").read_text(encoding="utf-8"))
    splits = json.loads((cache / "splits.json").read_text(encoding="utf-8"))
    scenes_meta = splits["scenes"]
    if len(scenes_meta) != 32:
        raise SystemExit(f"expected 32 scenes, found {len(scenes_meta)}")

    clean = np.load(cache / "clean.npy", mmap_mode="r")
    motion = motion_proxy(clean, scenes_meta, args.motion_step)

    missing_paired = sorted(set(s["name"] for s in scenes_meta) - set(paired["scenes"]))
    missing_density = sorted(set(s["name"] for s in scenes_meta) - set(density["scenes"]))
    if missing_paired or missing_density:
        raise SystemExit(f"missing scenes: paired={missing_paired} density={missing_density}")

    rows = []
    for scene in scenes_meta:
        name = scene["name"]
        p = paired["scenes"][name]
        d = density["scenes"][name]
        rows.append(
            {
                "scene": name,
                "frames": scene["length"],
                "motion": round(motion[name]["motion"], 4),
                "motion_pairs": motion[name]["motion_pairs"],
                "prior": round(float(p["prior"]), 4),
                "gop10_at_10": round(float(p["gop10"]), 4),
                "gop5_at_5": round(float(p["gop5"]), 4),
                "gop20_at_20": round(float(d["gop20_at_20"]), 4),
                "gop20_at_10": round(float(d["gop20_at_10"]), 4),
                "gop20_at_5": round(float(d["gop20_at_5"]), 4),
                "gain_gop10": round(float(p["gop10"]) - float(p["prior"]), 4),
                "gain_gop5": round(float(p["gop5"]) - float(p["prior"]), 4),
                "density_20to10": round(float(d["gop20_at_10"]) - float(d["gop20_at_20"]), 4),
                "density_20to5": round(float(d["gop20_at_5"]) - float(d["gop20_at_20"]), 4),
            }
        )
    rows.sort(key=lambda row: row["gain_gop5"])
    header = list(rows[0])
    with (out / "data.csv").open("w", encoding="utf-8") as handle:
        handle.write(",".join(header) + "\n")
        for row in rows:
            handle.write(",".join(str(row[name]) for name in header) + "\n")

    gain5 = np.array([row["gain_gop5"] for row in rows])
    gain10 = np.array([row["gain_gop10"] for row in rows])
    motion_values = np.array([row["motion"] for row in rows])
    density10 = np.array([row["density_20to10"] for row in rows])
    density5 = np.array([row["density_20to5"] for row in rows])

    order = np.argsort(motion_values)
    terciles = np.array_split(order, 3)
    summary = {
        "scene_count": len(rows),
        "motion_proxy": {
            "definition": "mean |GT_t - GT_{t-1}| over sampled consecutive pairs "
                          f"(every {args.motion_step} frames), 0-255 scale",
            "sampled_pairs_total": int(sum(row["motion_pairs"] for row in rows)),
            "min_scene": rows[int(np.argmin(motion_values))]["scene"],
            "max_scene": rows[int(np.argmax(motion_values))]["scene"],
        },
        "gains_vs_prior": {
            "gop10_mean": round(float(gain10.mean()), 4),
            "gop5_mean": round(float(gain5.mean()), 4),
            "gop10_min": round(float(gain10.min()), 4),
            "gop10_max": round(float(gain10.max()), 4),
            "gop5_min": round(float(gain5.min()), 4),
            "gop5_max": round(float(gain5.max()), 4),
            "positive_scenes_gop10": int((gain10 > 0).sum()),
            "positive_scenes_gop5": int((gain5 > 0).sum()),
        },
        "density_effect": {
            "20to10_mean": round(float(density10.mean()), 4),
            "20to5_mean": round(float(density5.mean()), 4),
            "20to5_positive_scenes": int((density5 > 0).sum()),
        },
        "motion_stratification": {
            "spearman_motion_vs_gain_gop10": round(float(spearman(motion_values, gain10)), 4),
            "spearman_motion_vs_gain_gop5": round(float(spearman(motion_values, gain5)), 4),
            "spearman_motion_vs_density_20to5": round(float(spearman(motion_values, density5)), 4),
            "terciles": [
                {
                    "label": label,
                    "scenes": len(group),
                    "motion_mean": round(float(motion_values[group].mean()), 4),
                    "gain_gop10_mean": round(float(gain10[group].mean()), 4),
                    "gain_gop5_mean": round(float(gain5[group].mean()), 4),
                    "density_20to5_mean": round(float(density5[group].mean()), 4),
                    "members": [rows[index]["scene"] for index in group],
                }
                for label, group in zip(("low", "mid", "high"), terciles)
            ],
            "note": "Correlation is not causation; motion is confounded with "
                    "texture and acquisition quality.",
        },
        "highlights": {
            scene: next(row for row in rows if row["scene"] == scene)
            for scene in sorted(HIGHLIGHT) if any(row["scene"] == scene for row in rows)
        },
    }

    # --- figure ---------------------------------------------------------
    fig = plt.figure(figsize=(14.0, 4.6))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.15, 1.0], wspace=0.28)

    ax = fig.add_subplot(grid[0, 0])
    labels = [row["scene"] for row in rows]
    colors = ["#C44E52" if name in HIGHLIGHT else "#4C72B0" for name in labels]
    ax.barh(np.arange(len(rows)), gain5, color=colors, height=0.72)
    ax.set_yticks(np.arange(len(rows)), labels, fontsize=6.5)
    ax.set_xlabel("GOP=5 matched-prior gain (dB)", fontsize=8)
    ax.set_title("(a) Per-scene gain, sorted", fontsize=9, loc="left")
    ax.grid(axis="x", alpha=0.25, linewidth=0.6)
    ax.axvline(0, color="0.4", linewidth=0.7)

    ax = fig.add_subplot(grid[0, 1])
    motion_order = np.argsort(motion_values)
    ax.plot(np.arange(len(rows)), density10[motion_order], marker="o", markersize=3.4,
            linewidth=1.2, color="#DD8452", label="L20 -> L10")
    ax.plot(np.arange(len(rows)), density5[motion_order], marker="s", markersize=3.4,
            linewidth=1.2, color="#55A868", label="L20 -> L5")
    ax.axhline(0, color="0.4", linewidth=0.7)
    ax.set_xlabel("scenes sorted by motion (low -> high)", fontsize=8)
    ax.set_ylabel("test-density gain (dB)", fontsize=8)
    ax.set_title("(b) Key-density benefit by scene", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(alpha=0.25, linewidth=0.6)

    ax = fig.add_subplot(grid[0, 2])
    ax.scatter(motion_values, gain5, s=26, color="#4C72B0", alpha=0.85, linewidths=0.7)
    for row in rows:
        if row["scene"] in HIGHLIGHT:
            ax.annotate(row["scene"].replace("_cif", ""),
                        (row["motion"], row["gain_gop5"]), fontsize=7,
                        xytext=(4, -3), textcoords="offset points", color="#C44E52")
    ax.set_xlabel("GT temporal-difference motion proxy", fontsize=8)
    ax.set_ylabel("GOP=5 gain over prior (dB)", fontsize=8)
    ax.set_title("(c) Motion vs gain", fontsize=9, loc="left")
    ax.grid(alpha=0.25, linewidth=0.6)
    rho = summary["motion_stratification"]["spearman_motion_vs_gain_gop5"]
    ax.text(0.03, 0.05, f"Spearman rho = {rho:+.2f}", transform=ax.transAxes, fontsize=8)

    fig.suptitle("Xiph 8-fold CV: per-scene gains, Key density and motion", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for suffix in ("png", "pdf"):
        fig.savefig(out / "figures" / f"xiph_scenes.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary["motion_stratification"], indent=2)[:1200])
    print(f"wrote {out}/data.csv, summary.json, figures/xiph_scenes.png")


if __name__ == "__main__":
    main()
