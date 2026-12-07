r"""Build the Xiph transfer report from the stored evaluation JSONs.

Reads the prior and burst test evaluations and prints/writes the same three-row
table used for the REDS results (input / prior / fusion) plus the per-scene
breakdown, so the two datasets can be compared on relative gains.

    python summarize_xiph.py `
        --prior runs/xiph_nafnet_v1/test_best.json `
        --burst runs/xiph_burstk6_v1-ssim/test_best.json `
        --out runs/xiph_transfer_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RATES = ("100", "200", "300", "400", "500")


def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", required=True)
    parser.add_argument("--burst", required=True)
    parser.add_argument("--out", default="runs/xiph_transfer_summary.json")
    args = parser.parse_args()

    prior, burst = load(args.prior), load(args.burst)
    summary = {"rates": {}, "mean": {}}
    header = (f"{'rate':>6} {'input':>8} {'prior':>8} {'burstk6':>8} "
              f"{'prior-in':>9} {'burst-prior':>12} {'burst-in':>9} "
              f"{'ssim in':>8} {'ssim prior':>11} {'ssim burst':>11}")
    print(header)
    print("-" * len(header))
    totals = {"input": 0.0, "prior": 0.0, "burst": 0.0,
              "ssim_in": 0.0, "ssim_prior": 0.0, "ssim_burst": 0.0}
    for rate in RATES:
        p = prior["rates"][rate]
        b = burst["rates"][rate]
        entry = {
            "input_psnr": p["input_psnr"]["mean"],
            "prior_psnr": p["metrics"]["psnr"]["mean"],
            "burst_psnr": b["metrics"]["psnr"]["mean"],
            "prior_gain": p["metrics"]["psnr"]["mean"] - p["input_psnr"]["mean"],
            "fusion_gain": b["metrics"]["psnr"]["mean"] - p["metrics"]["psnr"]["mean"],
            "burst_gain": b["metrics"]["psnr"]["mean"] - p["input_psnr"]["mean"],
            "input_ssim": p["input_ssim"]["mean"] if "input_ssim" in p else None,
            "prior_ssim": p["metrics"]["ssim"]["mean"],
            "burst_ssim": b["metrics"]["ssim"]["mean"],
            "count": b["count"],
            "burst_tier_c": b["acceptance"]["tier_c_pass_rate"],
            "burst_tier_b": b["acceptance"]["tier_b_pass_rate"],
        }
        totals["input"] += entry["input_psnr"] / len(RATES)
        totals["prior"] += entry["prior_psnr"] / len(RATES)
        totals["burst"] += entry["burst_psnr"] / len(RATES)
        totals["ssim_prior"] += entry["prior_ssim"] / len(RATES)
        totals["ssim_burst"] += entry["burst_ssim"] / len(RATES)
        if entry["input_ssim"] is not None:
            totals["ssim_in"] += entry["input_ssim"] / len(RATES)
        summary["rates"][rate] = entry
        print(f"{rate:>6} {entry['input_psnr']:>8.3f} {entry['prior_psnr']:>8.3f} "
              f"{entry['burst_psnr']:>8.3f} {entry['prior_gain']:>+9.3f} "
              f"{entry['fusion_gain']:>+12.3f} {entry['burst_gain']:>+9.3f} "
              f"{entry['input_ssim'] or 0:>8.4f} {entry['prior_ssim']:>11.4f} {entry['burst_ssim']:>11.4f}")

    summary["mean"] = {
        "input_psnr": totals["input"],
        "prior_psnr": totals["prior"],
        "burst_psnr": totals["burst"],
        "prior_gain": totals["prior"] - totals["input"],
        "fusion_gain": totals["burst"] - totals["prior"],
        "burst_gain": totals["burst"] - totals["input"],
        "input_ssim": totals["ssim_in"] if totals["ssim_in"] else None,
        "prior_ssim": totals["ssim_prior"],
        "burst_ssim": totals["ssim_burst"],
    }
    print("-" * len(header))
    mean = summary["mean"]
    print(f"{'mean':>6} {mean['input_psnr']:>8.3f} {mean['prior_psnr']:>8.3f} "
          f"{mean['burst_psnr']:>8.3f} {mean['prior_gain']:>+9.3f} "
          f"{mean['fusion_gain']:>+12.3f} {mean['burst_gain']:>+9.3f} "
          f"{mean['input_ssim'] or 0:>8.4f} {mean['prior_ssim']:>11.4f} {mean['burst_ssim']:>11.4f}")

    summary["files"] = {"prior": args.prior, "burst": args.burst}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
