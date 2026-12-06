r"""Compare two full-test evaluations (``evaluate_analog.py`` outputs).

    python compare_analog_test.py `
        --inputs base=runs/analog_burstk6_base64_48k_ssim_v1/test_best_ema.json `
                 deg=runs/analog_burstk6_base64_48k_deg_ssim_v1/test_best_ema.json `
        --out runs/analog_burstk6_deg_compare.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, help="label=json")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    runs = []
    for spec in args.inputs:
        label, path = spec.split("=", 1)
        runs.append((label, json.loads(Path(path).read_text(encoding="utf-8"))))

    rates = list(runs[0][1]["rates"].keys())
    header = f"{'rate':>6}{'metric':>22}"
    for label, _ in runs:
        header += f"{label:>26}"
    print(header)
    print("-" * len(header))
    summary = {}
    for rate in rates:
        for metric in ("psnr", "ssim", "tier_c_pass_rate", "tier_b_pass_rate", "tier_a_pass_rate"):
            row = f"{rate:>6}{metric:>22}"
            values = []
            for index, (label, payload) in enumerate(runs):
                entry = payload["rates"][rate]
                value = (entry["acceptance"][metric] if metric.endswith("rate")
                         else entry["metrics"][metric]["mean"])
                values.append(value)
                if index == 0:
                    row += f"{value:>26.4f}"
                else:
                    row += f"{value:>18.4f} ({value - values[0]:+.4f})"
            print(row)
        summary[rate] = {
            label: {
                "psnr": payload["rates"][rate]["metrics"]["psnr"]["mean"],
                "ssim": payload["rates"][rate]["metrics"]["ssim"]["mean"],
                "tier_c": payload["rates"][rate]["acceptance"]["tier_c_pass_rate"],
            }
            for label, payload in runs
        }
    # five-rate means
    means = {label: {"psnr": 0.0, "ssim": 0.0, "tier_c": 0.0} for label, _ in runs}
    for rate in rates:
        for label in means:
            for key in means[label]:
                means[label][key] += summary[rate][label][key] / len(rates)
    print("-" * len(header))
    for key in ("psnr", "ssim", "tier_c"):
        row = f"{'mean':>6}{key:>12}"
        values = []
        for index, (label, _) in enumerate(runs):
            value = means[label][key]
            values.append(value)
            row += f"{value:>26.4f}" if index == 0 else f"{value:>18.4f} ({value - values[0]:+.4f})"
        print(row)

    if args.out:
        payload = {
            "inputs": {label: path for label, path in (spec.split("=", 1) for spec in args.inputs)},
            "per_rate": summary,
            "mean": means,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
