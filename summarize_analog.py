r"""Aggregate the analog-data evaluation JSONs into a comparison table.

    conda run -n kun python summarize_analog.py `
        --runs runs\analog_nafnet_v1 runs\analog_v3_v1 `
        --out runs\analog_summary.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RATE_ORDER = ["100", "200", "300", "400", "500"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runs = []
    for run in args.runs:
        path = Path(run) / "test_best.json"
        if not path.exists():
            print(f"skip {run}: no test_best.json")
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        runs.append((run, payload))
    if not runs:
        raise SystemExit("no evaluation JSONs found")

    base = None
    for name, payload in runs:
        if "nafnet" in name:
            base = payload
            break
    if base is None:
        base = runs[0][1]
    base_name = next((name for name, payload in runs if payload is base), runs[0][0])

    lines = ["# Analog-data restoration comparison", ""]
    header = "| rate | input | " + " | ".join(Path(name).name for name, _ in runs) + " |"
    lines.append(header)
    lines.append("|---:|---:|" + "---:|" * len(runs))
    for rate in RATE_ORDER:
        if rate not in base["rates"]:
            continue
        cells = [f"{base['rates'][rate]['input_psnr']['mean']:.2f}"]
        for _, payload in runs:
            entry = payload["rates"].get(rate)
            cells.append(f"{entry['metrics']['psnr']['mean']:.2f}" if entry else "—")
        lines.append(f"| {rate} kSPS | " + " | ".join(cells) + " |")

    lines += ["", "## Per model", ""]
    for name, payload in runs:
        lines.append(f"### {Path(name).name}")
        lines.append("")
        lines.append("| rate | PSNR | gain vs input | SSIM | MS-SSIM | MAE | Tier B | Tier C |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for rate in RATE_ORDER:
            entry = payload["rates"].get(rate)
            if not entry:
                continue
            metrics = entry["metrics"]
            gain = metrics["psnr"]["mean"] - entry["input_psnr"]["mean"]
            lines.append(
                f"| {rate} kSPS | {metrics['psnr']['mean']:.2f} | {gain:+.2f} | "
                f"{metrics['ssim']['mean']:.4f} | {metrics['ms_ssim_std']['mean']:.4f} | "
                f"{metrics['mae_255']['mean']:.2f} | "
                f"{entry['acceptance']['tier_b_pass_rate']:.1%} | "
                f"{entry['acceptance']['tier_c_pass_rate']:.1%} |"
            )
        lines.append("")

    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
