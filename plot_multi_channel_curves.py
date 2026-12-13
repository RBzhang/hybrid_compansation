r"""Training-curve extraction for the attenuation runs (§7 ``training_curves/``).

Reads ``metrics.jsonl`` (50-step training log with periodic validation) and writes
a tidy CSV plus a two-panel figure:

* left: loss components vs step;
* right: validation PSNR per condition vs step (the quantity the checkpoint
  selection is based on) together with the condition-equal mean.

The validation points are strided, pre-registered subsets, not the full split, so
the curve is for monitoring and checkpoint selection; the formal test numbers come
from the full test evaluation.

Usage::

    python plot_multi_channel_curves.py `
        --run runs/attenuation_300ksps_20261213/a1_sfp_24k `
        --run runs/attenuation_300ksps_20261213/a1_sfp `
        --out-dir runs/attenuation_300ksps_20261213/training_curves
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument("--out-dir", default="runs/attenuation_300ksps_20261213/training_curves")
    parser.add_argument("--name", default="SFP_curves", help="output basename")
    return parser.parse_args()


def load_run(run_dir: Path) -> tuple[list[dict], list[dict]]:
    steps, validations = [], []
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        raise FileNotFoundError(path)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        steps.append(record)
        if "val" in record and isinstance(record["val"], dict):
            validations.append(record)
    return steps, validations


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    figure, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for run in args.run:
        run_dir = Path(run)
        tag = run_dir.name
        steps, validations = load_run(run_dir)
        for record in steps:
            rows.append({
                "run": tag,
                "step": record["step"],
                "train_loss": record.get("loss"),
                "rec": record.get("rec"),
                "gradient": record.get("gradient"),
                "multiscale": record.get("multiscale"),
                "hf": record.get("hf"),
                "fft": record.get("fft"),
                "img_per_sec": record.get("img_per_sec"),
                "val_psnr_condition_equal": (record.get("val") or {}).get("psnr_condition_equal"),
                "val_ema_psnr_condition_equal": (record.get("val_ema") or {}).get(
                    "psnr_condition_equal"
                ),
            })
        axes[0].plot([r["step"] for r in steps], [r.get("loss") for r in steps],
                     lw=0.9, label=f"{tag} loss")
        if validations:
            axes[1].plot([r["step"] for r in validations],
                         [r["val"]["psnr_condition_equal"] for r in validations],
                         marker="o", ms=3, lw=1.0, label=f"{tag} condition-equal")
            if any(r.get("val_ema") for r in validations):
                pairs = [(r["step"], r["val_ema"]["psnr_condition_equal"])
                         for r in validations if r.get("val_ema")]
                axes[1].plot([p[0] for p in pairs], [p[1] for p in pairs],
                             marker="s", ms=3, lw=1.0, ls="--", label=f"{tag} EMA")
            conditions = sorted(validations[-1]["val"]["per_condition_psnr"])
            for condition_id in conditions:
                axes[1].plot(
                    [r["step"] for r in validations],
                    [r["val"]["per_condition_psnr"][condition_id] for r in validations],
                    lw=0.7, ls=":", label=f"{tag} {condition_id}",
                )
        config_path = run_dir / "config.json"
        if config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            rows[-1]["lr"] = config.get("lr")
            rows[-1]["batch_size"] = config.get("batch_size")
            rows[-1]["crop_size"] = config.get("crop_size")
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("training loss")
    axes[0].set_yscale("log")
    axes[0].grid(alpha=0.25, lw=0.5)
    axes[0].legend(fontsize=5, frameon=False)
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("validation PSNR (dB)")
    axes[1].grid(alpha=0.25, lw=0.5)
    axes[1].legend(fontsize=4, frameon=False, ncol=2)
    figure.tight_layout()
    for extension in ("pdf", "png"):
        figure.savefig(out_dir / f"{args.name}.{extension}", dpi=300 if extension == "png" else None)
    plt.close(figure)

    fieldnames = sorted({key for row in rows for key in row})
    with open(out_dir / f"{args.name.lower()}.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out_dir / f"{args.name.lower()}.csv"} ({len(rows)} records) and SFP_curves.png")


if __name__ == "__main__":
    main()




