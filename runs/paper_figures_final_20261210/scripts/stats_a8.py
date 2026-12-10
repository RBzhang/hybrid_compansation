r"""Final statistics: A8 deg-flow vs clean-flow, paired per frame.

The round-2 summary subtracts two independently-computed CIs, which is not a CI
for the paired difference.  This script pairs the two per-frame dumps by
(rate, scene, frame) and bootstraps the difference directly over the 27 common
scenes (5000 resamples, seed 20261210).

Outputs: data/a8_paired.csv, data/a8_per_scene.csv, data/a8_summary.json,
         data/a8_source_audit.json (copied from the cache build)
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

RATES = (100, 200, 300, 400, 500)
CONDITIONS = ("noise30", "noise20", "drop30")
SEED = 20261210


def load_dump(path: Path) -> dict[tuple, float]:
    values = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            values[(row["scene"], int(row["frame"]), int(row["rate"]))] = float(row["psnr"])
    return values


def cluster_bootstrap(deltas: dict[str, list[float]], resamples: int = 5000) -> dict:
    scenes = sorted(deltas)
    rng = np.random.default_rng(SEED)
    means = []
    for _ in range(resamples):
        picked = rng.choice(len(scenes), len(scenes), replace=True)
        means.append(float(np.concatenate([deltas[scenes[position]] for position in picked]).mean()))
    values = np.concatenate([deltas[scene] for scene in scenes])
    return {
        "mean": round(float(values.mean()), 4),
        "ci95": [round(float(np.percentile(means, 2.5)), 4),
                 round(float(np.percentile(means, 97.5)), 4)],
        "win_rate": round(float((values > 0).mean()), 4),
        "frames": int(values.size), "scenes": len(scenes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="runs/paper_figures_revision_20261210/A8R")
    parser.add_argument("--cache-audit",
                        default="data/paper_figures_revision_20261210/a8/source_audit.json")
    parser.add_argument("--out", default="runs/paper_figures_final_20261210/data")
    args = parser.parse_args()
    results = Path(args.results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summary = {"pairs": {}, "definitions": {
        "delta": "deg_flow - clean_flow on the same (rate, scene, frame)",
        "ci": "27 scenes, scene-cluster bootstrap 5000 resamples, seed 20261210",
        "note": "not derived by subtracting the two variants' CIs against normal",
    }}
    rows, scene_rows = [], []
    for condition in CONDITIONS:
        clean = load_dump(results / f"praf_a8_{condition}_clean_flow.samples.jsonl")
        degraded = load_dump(results / f"praf_a8_{condition}_deg_flow.samples.jsonl")
        assert set(clean) == set(degraded), f"{condition}: target sets differ"
        assert len(clean) == 10800, f"{condition}: {len(clean)} frames"
        deltas = {key: degraded[key] - clean[key] for key in clean}
        by_scene = defaultdict(list)
        for key, value in deltas.items():
            by_scene[key[0]].append(value)
        summary["pairs"][condition] = {
            "frames": len(deltas),
            "scenes": len(by_scene),
            "overall": cluster_bootstrap(by_scene),
            "per_rate": {
                str(rate): cluster_bootstrap({
                    scene: [value for key, value in deltas.items()
                            if key[0] == scene and key[2] == rate]
                    for scene in by_scene
                })
                for rate in RATES
            },
        }
        for rate in RATES + ("all",):
            subset = deltas if rate == "all" else {k: v for k, v in deltas.items() if k[2] == rate}
            values = np.array(list(subset.values()))
            rows.append({"condition": condition, "rate_ksps": rate, "n": len(values),
                         "deg_minus_clean_mean": round(float(values.mean()), 4),
                         "deg_minus_clean_median": round(float(np.median(values)), 4),
                         "win_rate": round(float((values > 0).mean()), 4)})
        for scene in sorted(by_scene):
            scene_rows.append({"condition": condition, "scene": scene,
                               "frames": len(by_scene[scene]),
                               "deg_minus_clean_db": round(float(np.mean(by_scene[scene])), 4)})

    import csv
    with (out / "a8_paired.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out / "a8_per_scene.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scene_rows[0]))
        writer.writeheader()
        writer.writerows(scene_rows)
    audit_path = Path(args.cache_audit)
    if audit_path.exists():
        shutil.copy(audit_path, out / "a8_source_audit.json")
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        summary["source_consistency"] = {
            "seeding": audit["seeding"],
            "per_condition_first_rate": list(audit["per_condition"].items())[:1],
            "reuse_note": "each Key source is degraded once and reused by every target and "
                          "slot that references it",
        }
    (out / "a8_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    print(json.dumps({condition: summary["pairs"][condition]["overall"]
                      for condition in CONDITIONS}, indent=2))


if __name__ == "__main__":
    main()
