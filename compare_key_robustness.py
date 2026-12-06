r"""Compare several Key-robustness sweeps side by side.

Reads any number of ``evaluate_analog_key_robustness.py`` outputs and prints the
five-rate-mean restored PSNR per Key condition, with the delta of every later run
against the first (the clean-Key-trained baseline).

    python compare_key_robustness.py `
        --inputs baseline=runs/key_robustness_gop10.json deg=runs/key_robustness_gop10_deg.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# condition name -> short label used in the printed table
LABELS = {
    "clean": "clean",
    "noise40": "noise 40 dB",
    "noise35": "noise 35 dB",
    "noise30": "noise 30 dB",
    "noise25": "noise 25 dB",
    "noise20": "noise 20 dB",
    "quant8b": "quant 8 bit",
    "quant6b": "quant 6 bit",
    "quant4b": "quant 4 bit",
    "quant3b": "quant 3 bit",
    "drop5pct": "block loss 5%",
    "drop10pct": "block loss 10%",
    "drop20pct": "block loss 20%",
    "drop30pct": "block loss 30%",
    "shift1px": "shift 1 px",
    "shift2px": "shift 2 px",
    "rot0.5deg": "rotate 0.5 deg",
    "rot1.0deg": "rotate 1.0 deg",
    "occ10pct": "occlude 10%",
    "occ25pct": "occlude 25%",
    "occ40pct": "occlude 40%",
    "key=prior": "Key=prior (no Key)",
}


def mean_psnr(entry: dict) -> float:
    return sum(value["psnr"] for value in entry.values()) / max(len(entry), 1)


def mean_key_psnr(entry: dict) -> float:
    return sum(value["key_psnr"] for value in entry.values()) / max(len(entry), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, help="label=json")
    parser.add_argument("--out", default=None, help="optional JSON summary")
    args = parser.parse_args()

    runs: list[tuple[str, dict]] = []
    for spec in args.inputs:
        label, path = spec.split("=", 1)
        runs.append((label, json.loads(Path(path).read_text(encoding="utf-8"))))

    names = [name for name in runs[0][1]["conditions"] if name in LABELS]

    header = f"{'Key condition':<22}{'key PSNR':>9}"
    for label, _ in runs:
        header += f"{label:>22}"
    print(header)
    print("-" * len(header))

    summary: dict[str, dict[str, float]] = {}
    rows = []
    for name in names:
        entry = runs[0][1]["conditions"][name]
        row = f"{LABELS[name]:<22}{mean_key_psnr(entry):>9.2f}"
        values = []
        for index, (label, payload) in enumerate(runs):
            value = mean_psnr(payload["conditions"][name])
            values.append(value)
            if index == 0:
                row += f"{value:>22.2f}"
            else:
                row += f"{value:>15.2f} ({value - values[0]:+.2f})"
        print(row)
        summary[name] = {label: mean_psnr(payload["conditions"][name]) for label, payload in runs}
        rows.append((name, values))

    if len(runs) > 1:
        print("-" * len(header))
        print("delta summary (later run minus first)")
        for name, values in rows:
            deltas = [value - values[0] for value in values[1:]]
            joined = "  ".join(
                f"{runs[index + 1][0]}: {delta:+.2f} dB" for index, delta in enumerate(deltas)
            )
            print(f"  {LABELS[name]:<22}{joined}")

    if args.out:
        payload = {
            "inputs": {label: path for label, path in (spec.split("=", 1) for spec in args.inputs)},
            "mean_psnr": summary,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
