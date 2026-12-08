"""Paired per-scene analysis across the 8 Xiph CV folds.

Each fold's test scenes are disjoint, so concatenating the per-scene means over the
folds reconstructs an all-scene evaluation: 32 scenes, each predicted by the model
trained without it.  This script builds that table and reports:

* per-scene prior / GOP=10 / GOP=5 PSNR (one row per scene, all folds)
* mean ± sd over the 32 scenes
* paired win rates (GOP10 > prior, GOP5 > prior, GOP5 > GOP10)

Needs the per-scene means, which are stored in ``test_scenes.json`` next to each
fold's evaluation (written by ``export_xiph_cv_scenes.py``).

    python analyze_xiph_cv.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

RUNS = Path("runs")
RATES = ("100", "200", "300", "400", "500")


def scene_means(path: Path) -> dict[str, float] | None:
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    accumulator: dict[str, list[float]] = {}
    for row in rows:
        accumulator.setdefault(row["scene"], []).append(float(row["psnr"]))
    return {scene: sum(values) / len(values) for scene, values in accumulator.items()}


def main() -> None:
    table: dict[str, dict[str, float]] = {}
    for fold in range(8):
        base = RUNS / f"xiph_cv_fold{fold}_nafnet"
        sources = {
            "prior": base / "test_samples.jsonl",
            "gop10": RUNS / f"xiph_cv_fold{fold}_burstk6_gop10-ssim" / "test_gop10.samples.jsonl",
            "gop5": RUNS / f"xiph_cv_fold{fold}_burstk6_gop5-ssim" / "test_gop5.samples.jsonl",
        }
        for key, path in sources.items():
            means = scene_means(path)
            if means is None:
                print(f"fold {fold}: missing {path}")
                continue
            for scene, value in means.items():
                table.setdefault(scene, {})[key] = value

    complete = {scene: row for scene, row in table.items() if len(row) == 3}
    print(f"scenes with all three predictions: {len(complete)}/{len(table)}")
    if not complete:
        return

    header = f"{'scene':<24}{'prior':>8}{'gop10':>8}{'gop5':>8}{'g10-prior':>10}{'g5-prior':>10}{'g5-g10':>8}"
    print(header)
    paired = {"g10_prior": [], "g5_prior": [], "g5_g10": []}
    for scene in sorted(complete):
        row = complete[scene]
        d1, d2, d3 = row["gop10"] - row["prior"], row["gop5"] - row["prior"], row["gop5"] - row["gop10"]
        paired["g10_prior"].append(d1)
        paired["g5_prior"].append(d2)
        paired["g5_g10"].append(d3)
        print(f"{scene:<24}{row['prior']:>8.2f}{row['gop10']:>8.2f}{row['gop5']:>8.2f}"
              f"{d1:>+10.2f}{d2:>+10.2f}{d3:>+8.2f}")

    print()
    for key in ("prior", "gop10", "gop5"):
        values = [row[key] for row in complete.values()]
        print(f"{key:>6}: mean {statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}")
    for name, values in paired.items():
        wins = sum(1 for value in values if value > 0)
        print(f"{name:>10}: mean {statistics.mean(values):+.3f} dB, win rate {wins}/{len(values)} "
              f"({wins / len(values):.1%})")

    out = RUNS / "xiph_cv_paired.json"
    out.write_text(json.dumps({"scenes": complete, "paired": paired}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
