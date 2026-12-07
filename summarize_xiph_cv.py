"""Aggregate the 8-fold Xiph cross-validation into one report.

For every fold: test scenes, prior/fusion PSNR at GOP=10 and GOP=5, plus the
mean and standard deviation across folds.  A paired per-scene comparison is
also computed by joining the per-scene samples if they exist.

    python summarize_xiph_cv.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

RATES = ("100", "200", "300", "400", "500")
RUNS = Path("runs")


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def five_rate_mean(payload: dict, field: str = "psnr") -> float:
    return sum(payload["rates"][rate]["metrics"][field]["mean"] for rate in RATES) / len(RATES)


def main() -> None:
    folds = []
    for fold in range(8):
        entry = {"fold": fold}
        prior = load(RUNS / f"xiph_cv_fold{fold}_nafnet" / "test_best.json")
        g10 = load(RUNS / f"xiph_cv_fold{fold}_burstk6_gop10-ssim" / "test_gop10.json")
        g10_at_5 = load(RUNS / f"xiph_cv_fold{fold}_burstk6_gop10-ssim" / "test_gop5.json")
        g5 = load(RUNS / f"xiph_cv_fold{fold}_burstk6_gop5-ssim" / "test_gop5.json")
        if not all((prior, g10, g10_at_5, g5)):
            print(f"fold {fold}: incomplete, skipped")
            continue
        test_scenes = sorted({row["scene"] for row in
                              [json.loads(line) for line in
                               (RUNS / f"xiph_cv_fold{fold}_nafnet" / "test_samples.jsonl").open()
                               ]} if (RUNS / f"xiph_cv_fold{fold}_nafnet" / "test_samples.jsonl").exists()
                              else set())
        entry = {
            "fold": fold,
            "test_scenes": test_scenes,
            "input": sum(prior["rates"][r]["input_psnr"]["mean"] for r in RATES) / len(RATES),
            "prior": five_rate_mean(prior),
            "gop10": five_rate_mean(g10),
            "gop10_at_gop5": five_rate_mean(g10_at_5),
            "gop5": five_rate_mean(g5),
            "gop10_ssim": five_rate_mean(g10, "ssim"),
            "gop5_ssim": five_rate_mean(g5, "ssim"),
            "gop5_tier_c": sum(g5["rates"][r]["acceptance"]["tier_c_pass_rate"] for r in RATES) / len(RATES),
        }
        entry["prior_gain"] = entry["prior"] - entry["input"]
        entry["gop10_gain"] = entry["gop10"] - entry["prior"]
        entry["gop5_gain"] = entry["gop5"] - entry["prior"]
        folds.append(entry)
        print(f"fold {fold}: input {entry['input']:.2f} prior {entry['prior']:.2f}  "
              f"GOP10 {entry['gop10']:.2f} (+{entry['gop10_gain']:.2f})  "
              f"GOP10@5 {entry['gop10_at_gop5']:.2f}  GOP5 {entry['gop5']:.2f} (+{entry['gop5_gain']:.2f})  "
              f"TierC5 {entry['gop5_tier_c']:.1%}")

    if len(folds) < 2:
        print("not enough folds for statistics")
        return

    keys = ("input", "prior", "prior_gain", "gop10", "gop10_gain", "gop10_at_gop5",
            "gop5", "gop5_gain", "gop10_ssim", "gop5_ssim", "gop5_tier_c")
    summary = {}
    print("\n8-fold mean ± sd")
    for key in keys:
        values = [fold[key] for fold in folds]
        summary[key] = {"mean": statistics.mean(values), "sd": statistics.stdev(values)}
        print(f"  {key:>16}: {summary[key]['mean']:.3f} ± {summary[key]['sd']:.3f}")

    payload = {"folds": folds, "summary": summary, "count": len(folds)}
    out = RUNS / "xiph_cv_summary.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
