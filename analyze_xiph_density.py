"""Per-scene paired analysis for the Xiph density round (all 8 folds).

Joins the per-scene PSNR means of the single-frame prior, the GOP=20-trained
model at three test densities, and the density-matched GOP=10 / GOP=5 models.
Every scene appears exactly once (one fold's test set), so the table is a full
32-scene evaluation.

    python analyze_xiph_density.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

R = Path("runs")
FOLDS = range(8)


def scene_means(path: Path) -> dict[str, float]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    accumulator: dict[str, list[float]] = {}
    for row in rows:
        accumulator.setdefault(row["scene"], []).append(float(row["psnr"]))
    return {scene: sum(values) / len(values) for scene, values in accumulator.items()}


SOURCES = {
    "prior": lambda fold: R / f"xiph_cv_fold{fold}_nafnet" / "test_samples.jsonl",
    "gop20_at_20": lambda fold: R / f"xiph_cv_fold{fold}_burstk6_gop20-ssim" / "test_gop20.samples.jsonl",
    "gop20_at_10": lambda fold: R / f"xiph_cv_fold{fold}_burstk6_gop20-ssim" / "test_gop10.samples.jsonl",
    "gop20_at_5": lambda fold: R / f"xiph_cv_fold{fold}_burstk6_gop20-ssim" / "test_gop5.samples.jsonl",
    "gop10_at_10": lambda fold: R / f"xiph_cv_fold{fold}_burstk6_gop10-ssim" / "test_gop10.samples.jsonl",
    "gop10_at_5": lambda fold: R / f"xiph_cv_fold{fold}_burstk6_gop10-ssim" / "test_gop5.samples.jsonl",
    "gop5_at_5": lambda fold: R / f"xiph_cv_fold{fold}_burstk6_gop5-ssim" / "test_gop5.samples.jsonl",
}


def main() -> None:
    table: dict[str, dict[str, float]] = {}
    for fold in FOLDS:
        for key, factory in SOURCES.items():
            path = factory(fold)
            if not path.exists():
                print(f"missing {path}")
                continue
            for scene, value in scene_means(path).items():
                table.setdefault(scene, {})[key] = value

    complete = {scene: row for scene, row in table.items() if len(row) == len(SOURCES)}
    print(f"scenes with all {len(SOURCES)} predictions: {len(complete)}")

    comparisons = {
        "gop20_at_20 - prior": lambda row: row["gop20_at_20"] - row["prior"],
        "gop20_at_5 - prior": lambda row: row["gop20_at_5"] - row["prior"],
        "gop20_at_10 - gop10_at_10": lambda row: row["gop20_at_10"] - row["gop10_at_10"],
        "gop20_at_5 - gop10_at_5": lambda row: row["gop20_at_5"] - row["gop10_at_5"],
        "gop20_at_5 - gop5_at_5": lambda row: row["gop20_at_5"] - row["gop5_at_5"],
        "gop20_at_5 - gop20_at_20": lambda row: row["gop20_at_5"] - row["gop20_at_20"],
        "gop20_at_10 - gop20_at_20": lambda row: row["gop20_at_10"] - row["gop20_at_20"],
    }
    results = {}
    print(f"\n{'scene':<24}" + "".join(f"{key:>22}" for key in
          ("prior", "gop20@20", "gop20@10", "gop20@5", "gop10@10", "gop5@5")))
    for scene in sorted(complete):
        row = complete[scene]
        print(f"{scene:<24}" + "".join(f"{row[key]:>22.2f}" for key in
              ("prior", "gop20_at_20", "gop20_at_10", "gop20_at_5", "gop10_at_10", "gop5_at_5")))

    print()
    for name, function in comparisons.items():
        values = [function(row) for row in complete.values()]
        wins = sum(1 for value in values if value > 0)
        results[name] = {"mean": statistics.mean(values), "sd": statistics.stdev(values),
                         "wins": wins, "n": len(values)}
        print(f"{name:>28}: {results[name]['mean']:+.3f} ± {results[name]['sd']:.3f}  "
              f"win {wins}/{len(values)} ({wins / len(values):.1%})")

    for label, keys in (("means", ("prior", "gop20_at_20", "gop20_at_10", "gop20_at_5", "gop10_at_10", "gop5_at_5")),):
        print()
        for key in keys:
            values = [row[key] for row in complete.values()]
            print(f"  {key:>12}: {statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}")

    out = R / "xiph_cv_density_paired.json"
    out.write_text(json.dumps({"scenes": complete, "comparisons": results}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
