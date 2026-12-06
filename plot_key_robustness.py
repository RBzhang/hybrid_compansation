r"""Plot Key-degradation curves from evaluate_analog_key_robustness.py output."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mean_over_rates(entry: dict) -> tuple[float, float]:
    rates = list(entry.keys())
    psnr = float(np.mean([entry[r]["psnr"] for r in rates]))
    key = float(np.mean([entry[r]["key_psnr"] for r in rates]))
    return key, psnr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, help="label=json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    colors = {"noise": "#1f77b4", "quant": "#ff7f0e", "drop": "#2ca02c",
              "occ": "#d62728", "shift": "#9467bd", "rot": "#8c564b"}
    labels = {"noise": "Gaussian noise", "quant": "quantisation", "drop": "block loss",
              "occ": "occlusion", "shift": "pixel shift", "rot": "rotation"}
    for spec in args.inputs:
        label, path = spec.split("=", 1)
        data = load(path)
        clean = mean_over_rates(data["conditions"]["clean"])
        ax.axhline(clean[1], color="#444444", linestyle="--", linewidth=1.0,
                   label=f"{label}: clean Key ({clean[1]:.2f} dB)")
        prior = mean_over_rates(data["conditions"]["key=prior"])
        ax.axhline(prior[1], color="#bbbbbb", linestyle=":", linewidth=1.0,
                   label=f"{label}: no Key ({prior[1]:.2f} dB)")
        for family in colors:
            xs, ys = [], []
            for name, entry in sorted(data["conditions"].items()):
                if not name.startswith(family):
                    continue
                key, psnr = mean_over_rates(entry)
                xs.append(key)
                ys.append(psnr)
            if xs:
                order = np.argsort(xs)
                ax.plot(np.asarray(xs)[order], np.asarray(ys)[order], marker="o",
                        color=colors[family], label=f"{label}: {labels[family]}", linewidth=1.2)
    ax.set_xlabel("Key PSNR vs clean Key (dB)")
    ax.set_ylabel("Restored PSNR (dB)")
    ax.set_title("Sensitivity to Key degradation")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="lower right")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()


