r"""A5-R: matched-prior per-scene gains for Xiph at L=10 and L=5.

Round 1 subtracted the L10-based ``prior`` field from the L5 PRAF numbers, which
is not a same-frame gain.  This script matches every PRAF frame to the SFP value
of the *same* frame:

  L10: PRAF(L10 dump) - SFP(same id)
  L5 : PRAF(L5 dump)  - SFP(same id), where the L5 targets are a subset of the
       L10 SFP dump (frame % 5 != 0 implies frame % 10 != 0)

L20 is not reported: its target set contains frames divisible by 10, which the
per-fold SFP dumps (evaluated at L=10) do not cover, so a matched gain would need
new inference.  Stated as deferred instead of mixing priors.

Motion proxy and the 32-scene stratification are reused from the round-1 A5 table
(GT consecutive-frame absolute difference, 0-255 scale, every 3rd frame).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RATES = (100, 200, 300, 400, 500)


def load_dump(path: Path) -> dict[tuple, float]:
    values = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            values[(row["scene"], int(row["frame"]), int(row["rate"]))] = float(row["psnr"])
    return values


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1, dtype=float)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--round1", default="runs/paper_figures_20261210")
    parser.add_argument("--fold-json", default="data/xiph_cache/xiph_folds.json")
    parser.add_argument("--out", default="rev_work/results/A5R")
    args = parser.parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    folds_payload = json.loads(Path(args.fold_json).read_text(encoding="utf-8"))
    scene_fold = {}
    for entry in folds_payload["folds"]:
        for scene in entry["test"]:
            scene_fold[scene] = entry["fold"]

    sfp: dict[tuple, float] = {}
    praf10: dict[tuple, float] = {}
    praf5: dict[tuple, float] = {}
    for fold in range(8):
        sfp.update(load_dump(Path(args.runs) / f"xiph_cv_fold{fold}_nafnet/test_samples.jsonl"))
        praf10.update(load_dump(
            Path(args.runs) / f"xiph_cv_fold{fold}_burstk6_gop10-ssim/test_gop10.samples.jsonl"))
        praf5.update(load_dump(
            Path(args.runs) / f"xiph_cv_fold{fold}_burstk6_gop10-ssim/test_gop5.samples.jsonl"))

    # SFP was evaluated at L=10, so it covers frame % 10 != 0; L5 targets are a subset.
    l10_ids = set(praf10) & set(sfp)
    l5_ids = set(praf5) & set(sfp)
    if l10_ids != set(praf10):
        print(f"note: {len(set(praf10) - l10_ids)} L10 targets have no SFP value")
    audit = {
        "sfp_frames": len(sfp),
        "praf10_frames": len(praf10),
        "praf5_frames": len(praf5),
        "matched_L10": len(l10_ids),
        "matched_L5": len(l5_ids),
        "L5_subset_of_L10": l5_ids <= l10_ids,
        "scenes_L10": len({key[0] for key in l10_ids}),
        "scenes_L5": len({key[0] for key in l5_ids}),
        "L20": "deferred: L20 targets include frames divisible by 10, absent from the "
               "L=10 SFP dumps; a matched L20 prior would need new inference",
    }

    def per_scene(ids, left, right=None):
        buckets = defaultdict(list)
        for key in ids:
            value = left[key] - right[key] if right is not None else left[key]
            buckets[key[0]].append(value)
        return {scene: float(np.mean(values)) for scene, values in buckets.items()}

    gain10 = per_scene(l10_ids, praf10, sfp)
    gain5 = per_scene(l5_ids, praf5, sfp)

    motion = {}
    round1_table = Path(args.round1) / "A5/data.csv"
    if round1_table.exists():
        with round1_table.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                motion[row["scene"]] = float(row["motion"])

    scenes = sorted(set(gain10) & set(gain5) & set(motion))
    summary = {
        "audit": audit,
        "gain": {
            "L10": {
                "frames": len(l10_ids), "scenes": len(gain10),
                "frame_equal": round(float(np.mean([gain10[s] for s in scenes])), 4),
                "sequence_equal": round(float(np.mean([gain10[s] for s in scenes])), 4),
            },
            "L5": {
                "frames": len(l5_ids), "scenes": len(gain5),
                "frame_equal": round(float(np.mean([gain5[s] for s in scenes])), 4),
                "sequence_equal": round(float(np.mean([gain5[s] for s in scenes])), 4),
            },
        },
        "fold_equal": {
            label: round(float(np.mean([
                np.mean([values[scene] for scene in scenes if scene_fold[scene] == fold])
                for fold in sorted({scene_fold[scene] for scene in scenes})
                if any(scene_fold[s] == fold for s in scenes)
            ])), 4)
            for label, values in (("L10", gain10), ("L5", gain5))
        },
        "motion": {
            "definition": "GT |F_t - F_{t-1}| mean over every 3rd frame, 0-255 scale",
            "scenes": len(scenes),
        },
        "spearman": {},
        "terciles": {},
        "cross_check_round1": {"gain_L10_expected": 3.7787, "rho_L10_expected": -0.7248},
    }
    motion_values = np.array([motion[scene] for scene in scenes])
    for label, values in (("L10", gain10), ("L5", gain5)):
        series = np.array([values[scene] for scene in scenes])
        summary["spearman"][label] = round(spearman(motion_values, series), 4)
        order = np.argsort(motion_values)
        groups = np.array_split(order, 3)
        summary["terciles"][label] = [
            {
                "label": name, "scenes": len(group),
                "motion_mean": round(float(motion_values[group].mean()), 4),
                "gain_mean": round(float(series[group].mean()), 4),
            }
            for name, group in zip(("low", "mid", "high"), groups)
        ]

    rows = [
        {"scene": scene, "fold": scene_fold[scene], "motion": round(motion[scene], 4),
         "gain_L10_db": round(gain10[scene], 4), "gain_L5_db": round(gain5[scene], 4),
         "L5_minus_L10_db": round(gain5[scene] - gain10[scene], 4)}
        for scene in scenes
    ]
    header = list(rows[0])
    with (out / "data.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9))
    ax = axes[0]
    order = np.argsort([gain5[scene] for scene in scenes])
    ax.barh(np.arange(len(scenes)), [gain5[scenes[i]] for i in order],
            color="#55A868", height=0.7)
    ax.set_yticks(np.arange(len(scenes)), [scenes[i] for i in order], fontsize=6)
    ax.set_xlabel("L=5 matched-prior gain (dB)")
    ax.set_title("(a) L=5 same-frame gain, 32 scenes", fontsize=9, loc="left")
    ax.grid(axis="x", alpha=0.25, linewidth=0.6)

    ax = axes[1]
    ax.scatter(motion_values, [gain5[scene] for scene in scenes], s=26, color="#55A868")
    ax.scatter(motion_values, [gain10[scene] for scene in scenes], s=26, color="#4C72B0",
               marker="s", alpha=0.7)
    ax.set_xlabel("GT motion proxy")
    ax.set_ylabel("matched-prior gain (dB)")
    ax.set_title("(b) motion vs matched gain", fontsize=9, loc="left")
    ax.legend(["L=5", "L=10"], frameon=False, fontsize=8)
    ax.grid(alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out / "figures" / f"a5r_motion.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({"audit": audit, "gain": summary["gain"],
                      "fold_equal": summary["fold_equal"],
                      "spearman": summary["spearman"]}, indent=2))


if __name__ == "__main__":
    main()
