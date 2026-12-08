"""Cross-density aggregation for the Xiph 8-fold CV.

Two rounds were run on the same folds and the same per-fold priors:

* GOP=10 round: burstk6 trained on GOP=10, evaluated at GOP=10 and GOP=5;
  plus a separate burstk6 trained on GOP=5.
* GOP=20 round: burstk6 trained on GOP=20, evaluated at GOP=20, 10 and 5.

This script builds the density matrix (train density x test density), the
per-rate table and the paired per-scene deltas, and writes
``runs/xiph_cv_density_summary.json``.

    python summarize_xiph_cv_density.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

R = Path("runs")
RATES = ("100", "200", "300", "400", "500")
FOLDS = range(8)


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def five(payload: dict) -> float:
    return sum(payload["rates"][rate]["metrics"]["psnr"]["mean"] for rate in RATES) / len(RATES)


def five_ssim(payload: dict) -> float:
    return sum(payload["rates"][rate]["metrics"]["ssim"]["mean"] for rate in RATES) / len(RATES)


def five_tier_c(payload: dict) -> float:
    return sum(payload["rates"][rate]["acceptance"]["tier_c_pass_rate"] for rate in RATES) / len(RATES)


def main() -> None:
    per_fold = []
    for fold in FOLDS:
        prior = load(R / f"xiph_cv_fold{fold}_nafnet" / "test_best.json")
        entries = {
            "gop20_trained_at_20": load(R / f"xiph_cv_fold{fold}_burstk6_gop20-ssim" / "test_gop20.json"),
            "gop20_trained_at_10": load(R / f"xiph_cv_fold{fold}_burstk6_gop20-ssim" / "test_gop10.json"),
            "gop20_trained_at_5": load(R / f"xiph_cv_fold{fold}_burstk6_gop20-ssim" / "test_gop5.json"),
            "gop10_trained_at_10": load(R / f"xiph_cv_fold{fold}_burstk6_gop10-ssim" / "test_gop10.json"),
            "gop10_trained_at_5": load(R / f"xiph_cv_fold{fold}_burstk6_gop10-ssim" / "test_gop5.json"),
            "gop5_trained_at_5": load(R / f"xiph_cv_fold{fold}_burstk6_gop5-ssim" / "test_gop5.json"),
        }
        if prior is None or any(value is None for value in entries.values()):
            print(f"fold {fold}: incomplete")
            continue
        row = {"fold": fold, "input": sum(prior["rates"][r]["input_psnr"]["mean"] for r in RATES) / 5,
               "prior": five(prior)}
        for key, payload in entries.items():
            row[key] = five(payload)
        row["gop20_ssim_at_20"] = five_ssim(entries["gop20_trained_at_20"])
        row["gop20_tier_c_at_20"] = five_tier_c(entries["gop20_trained_at_20"])
        per_fold.append(row)

    keys = ("input", "prior", "gop20_trained_at_20", "gop20_trained_at_10", "gop20_trained_at_5",
            "gop10_trained_at_10", "gop10_trained_at_5", "gop5_trained_at_5")
    print(f"{'fold':>5}" + "".join(f"{key:>22}" for key in keys))
    for row in per_fold:
        print(f"{row['fold']:>5}" + "".join(f"{row[key]:>22.2f}" for key in keys))

    summary = {}
    print("\n8-fold mean ± sd")
    for key in keys:
        values = [row[key] for row in per_fold]
        summary[key] = {"mean": statistics.mean(values), "sd": statistics.stdev(values)}
        print(f"  {key:>22}: {summary[key]['mean']:.3f} ± {summary[key]['sd']:.3f}")

    # gains over the prior
    print("\ngain over the same fold's single-frame prior")
    gains = {}
    for key in keys[2:]:
        values = [row[key] - row["prior"] for row in per_fold]
        gains[key] = {"mean": statistics.mean(values), "sd": statistics.stdev(values)}
        print(f"  {key:>22}: {gains[key]['mean']:+.3f} ± {gains[key]['sd']:.3f}")

    # per-rate breakdown for the GOP=20-trained model at each density
    print("\nper-rate means (GOP=20-trained model)")
    header = f"{'rate':>6}{'input':>9}{'prior':>9}{'@GOP20':>9}{'@GOP10':>9}{'@GOP5':>9}{'g20-prior':>11}{'g20@10-prior':>14}{'g20@5-prior':>13}"
    print(header)
    per_rate = {}
    for rate in RATES:
        row = {}
        for fold in FOLDS:
            prior = load(R / f"xiph_cv_fold{fold}_nafnet" / "test_best.json")
            row.setdefault("input", []).append(prior["rates"][rate]["input_psnr"]["mean"])
            row.setdefault("prior", []).append(prior["rates"][rate]["metrics"]["psnr"]["mean"])
            for density, name in ((20, "at20"), (10, "at10"), (5, "at5")):
                payload = load(R / f"xiph_cv_fold{fold}_burstk6_gop20-ssim" / f"test_gop{density}.json")
                row.setdefault(name, []).append(payload["rates"][rate]["metrics"]["psnr"]["mean"])
        means = {key: statistics.mean(values) for key, values in row.items()}
        per_rate[rate] = means
        print(f"{rate:>6}{means['input']:9.2f}{means['prior']:9.2f}{means['at20']:9.2f}{means['at10']:9.2f}"
              f"{means['at5']:9.2f}{means['at20'] - means['prior']:+11.2f}"
              f"{means['at10'] - means['prior']:+14.2f}{means['at5'] - means['prior']:+13.2f}")

    payload = {
        "folds": per_fold,
        "summary": summary,
        "gains_over_prior": gains,
        "per_rate_gop20_model": per_rate,
        "training": {
            "gop20_trained_at_20": "runs/xiph_cv_fold*_burstk6_gop20-ssim/test_gop20.json",
            "gop20_trained_at_10": "runs/xiph_cv_fold*_burstk6_gop20-ssim/test_gop10.json",
            "gop20_trained_at_5": "runs/xiph_cv_fold*_burstk6_gop20-ssim/test_gop5.json",
        },
    }
    out = R / "xiph_cv_density_summary.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
