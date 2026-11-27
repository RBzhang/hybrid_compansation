"""Plot the fidelity report produced by ``evaluate_fidelity_report.py``.

Writes three paper-ready figures (English labels to avoid font dependencies):

* ``fidelity_tier_pass.png``  — frame-level pass rate per acceptance framework
* ``fidelity_psnr_ssim.png``  — per-frame PSNR vs SSIM with tier boundaries
* ``fidelity_psnr_dist.png``  — per-frame PSNR distribution per run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SHORT = {
    "0dB N0": "0dB N0",
    "0dB N1 clean-key": "0dB N1",
    "-50dB N0": "-50 N0",
    "-50dB Warp v1": "-50 Warp",
    "-60dB N0": "-60 N0",
    "-60dB Warp v2": "-60 Warp",
    "-70dB N0": "-70 N0",
    "-70dB Warp v2": "-70 Warp",
    "wireless N0": "WL N0",
    "wireless Warp v1": "WL Warp",
    "-10dB Warp(-70 weights, not trained)": "-10 xfer",
    "-20dB Warp(-70 weights, not trained)": "-20 xfer",
    "-40dB Warp(-70 weights, not trained)": "-40 xfer",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True)
    parser.add_argument("--samples-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def load_samples(path: Path) -> dict[str, np.ndarray]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    keys = [key for key, value in rows[0].items() if isinstance(value, (int, float)) and not isinstance(value, bool)]
    return {key: np.array([row[key] for row in rows], dtype=float) for key in keys}


def main() -> None:
    args = parse_args()
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = report["runs"]
    labels = [SHORT.get(run["label"], run["label"]) for run in runs]

    # 1) acceptance pass rates
    frameworks = [("Tier C+ (PSNR>=25 & SSIM>=0.90)", "any_tier_pass_rate"),
                  ("Human visual (PSNR>=30 & SSIM>=0.95)", "host_visual"),
                  ("Downstream structure", "downstream")]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    width = 0.26
    x = np.arange(len(runs))
    for index, (name, key) in enumerate(frameworks):
        if key == "any_tier_pass_rate":
            values = [run["acceptance"]["tiered"]["any_tier_pass_rate"] * 100 for run in runs]
        else:
            values = [run["acceptance"][key]["tiers"][0]["pass_rate"] * 100 for run in runs]
        ax.bar(x + (index - 1) * width, values, width, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("frames passing (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Frame-level acceptance of restored frames vs clean original (test, non-key)")
    fig.tight_layout()
    fig.savefig(out_dir / "fidelity_tier_pass.png", dpi=200)
    plt.close(fig)

    # 2) PSNR vs SSIM scatter with tier boundaries
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    markers = ["o", "s", "^", "D", "v", "P", "*", "X"]
    for index, run in enumerate(runs):
        path = Path(args.samples_dir) / f"{run['label'].replace(' ', '_')}.jsonl"
        if not path.exists():
            continue
        samples = load_samples(path)
        step = max(len(samples["psnr_db"]) // 600, 1)
        ax.scatter(
            samples["psnr_db"][::step],
            samples["ssim"][::step],
            s=9,
            alpha=0.55,
            marker=markers[index % len(markers)],
            label=labels[index],
        )
    for psnr, ssim, text in ((25, 0.90, "C"), (30, 0.95, "B"), (35, 0.98, "A")):
        ax.axvline(psnr, color="grey", linestyle="--", linewidth=0.8)
        ax.axhline(ssim, color="grey", linestyle="--", linewidth=0.8)
        ax.text(psnr + 0.2, 0.42, f"Tier {text}", fontsize=8, color="grey")
    ax.set_xlabel("PSNR (dB)")
    ax.set_ylabel("SSIM")
    ax.set_xlim(12, 40)
    ax.set_ylim(0.35, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2, loc="lower right")
    ax.set_title("Per-frame fidelity gap to the clean original")
    fig.tight_layout()
    fig.savefig(out_dir / "fidelity_psnr_ssim.png", dpi=200)
    plt.close(fig)

    # 3) PSNR distribution per run
    fig, ax = plt.subplots(figsize=(11, 4.2))
    data = []
    for run in runs:
        path = Path(args.samples_dir) / f"{run['label'].replace(' ', '_')}.jsonl"
        data.append(load_samples(path)["psnr_db"] if path.exists() else np.array([np.nan]))
    box = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6)
    for patch in box["boxes"]:
        patch.set_facecolor("#cfe2f3")
    ax.axhline(25, color="orange", linestyle="--", linewidth=1, label="Tier C PSNR gate (25 dB)")
    ax.axhline(30, color="green", linestyle="--", linewidth=1, label="Tier B PSNR gate (30 dB)")
    ax.set_xticks(range(1, len(runs) + 1))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("per-frame PSNR (dB)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Per-frame PSNR distribution (box = IQR, whiskers = 1.5 IQR)")
    fig.tight_layout()
    fig.savefig(out_dir / "fidelity_psnr_dist.png", dpi=200)
    plt.close(fig)
    print(f"wrote figures to {out_dir}")


if __name__ == "__main__":
    main()
