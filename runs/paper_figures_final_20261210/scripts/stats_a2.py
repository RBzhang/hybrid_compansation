r"""Final statistics: A2 joint vs pure gates, per rate and overall.

The revision found that the round-2 README quoted the *joint* Q25 in the
"pure PSNR>=25" column.  This script recomputes both definitions from the frozen
per-frame table and writes the corrected table used by the final figures.

Definitions (stated in every figure caption):
    Q25 = PSNR >= 25 dB AND SSIM >= 0.90
    Q30 = PSNR >= 30 dB AND SSIM >= 0.95
    pure PSNR>=25 / >=30 are reported separately and are NOT Q-gates.

Inputs: runs/paper_figures_20261210/A2/data.csv (frozen round-1 table).
Outputs: data/a2_gates.csv, data/a2_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper_figures_revision_20261210" / "scripts"))
from a2r_quality import cluster_bootstrap  # reuse the scene-cluster bootstrap

RATES = (100, 200, 300, 400, 500)
SYSTEMS = ("raw", "sfp12k", "sfp24k", "praf")
NAMES = {"raw": "Raw", "sfp12k": "SFP12k", "sfp24k": "SFP24k", "praf": "PRAF"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", default="runs/paper_figures_20261210/A2/data.csv")
    parser.add_argument("--out", default="runs/paper_figures_final_20261210/data")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(Path(args.table).open(encoding="utf-8")))
    for row in rows:
        for key, value in list(row.items()):
            if key != "scene":
                row[key] = float(value) if ("." in value or "e" in value) else int(value)

    assert len({(r["scene"], r["frame"], r["rate"]) for r in rows}) == len(rows) == 10800
    assert {int(r["rate"]) for r in rows} == set(RATES)
    assert all(sum(1 for r in rows if r["rate"] == rate) == 2160 for rate in RATES)

    table = []
    for name in SYSTEMS:
        for rate in RATES + ("all",):
            subset = rows if rate == "all" else [r for r in rows if r["rate"] == rate]
            psnr = np.array([r[f"{name}_psnr"] for r in subset])
            ssim = np.array([r[f"{name}_ssim"] for r in subset])
            table.append({
                "method": NAMES[name],
                "rate_ksps": rate,
                "n": len(subset),
                "psnr_mean": round(float(psnr.mean()), 4),
                "ssim_mean": round(float(ssim.mean()), 4),
                "Q25_joint_pct": round(100 * float(((psnr >= 25) & (ssim >= 0.90)).mean()), 3),
                "Q30_joint_pct": round(100 * float(((psnr >= 30) & (ssim >= 0.95)).mean()), 3),
                "psnr_ge_25_pct": round(100 * float((psnr >= 25).mean()), 3),
                "psnr_ge_30_pct": round(100 * float((psnr >= 30).mean()), 3),
                "ssim_ge_090_pct": round(100 * float((ssim >= 0.90).mean()), 3),
            })
    with (out / "a2_gates.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    def paired(left: str, right: str) -> dict:
        buckets: dict[str, list[float]] = {}
        for row in rows:
            buckets.setdefault(row["scene"], []).append(
                row[f"{left}_psnr"] - row[f"{right}_psnr"])
        return cluster_bootstrap(buckets)

    summary = {
        "definitions": {
            "Q25": "PSNR >= 25 dB AND SSIM >= 0.90",
            "Q30": "PSNR >= 30 dB AND SSIM >= 0.95",
            "psnr_ge_25_pct": "pure PSNR threshold, NOT a Q-gate",
            "correction": "round 2 quoted the joint Q25 (71.4%) in the pure-PSNR column; "
                          "pure PSNR>=25 for PRAF is 97.0% and the other systems are not zero",
        },
        "paired": {
            "praf_minus_sfp24k": paired("praf", "sfp24k"),
            "praf_minus_raw": paired("praf", "raw"),
            "sfp12k_minus_sfp24k": paired("sfp12k", "sfp24k"),
        },
        "ci_unit": "27 scenes, scene-cluster bootstrap 5000 resamples, seed 20261210",
        "note": "the round-1 A2 analysis already used the scene-cluster bootstrap; "
                "the round-2 README wrongly described it as a frame-level CI",
    }
    (out / "a2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    for row in table:
        if row["rate_ksps"] == "all":
            print(row)
    print(json.dumps({k: v["delta_mean"] for k, v in summary["paired"].items()}))


if __name__ == "__main__":
    main()
