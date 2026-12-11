r"""A-S4: reference-only interpolation baselines (no analog observation used).

Both baselines see exactly the same GT reference frames as the Hybrid system at
L=5 and nothing else:

    hold   : repeat the previous reference frame
    linear : linear blend between the previous and next reference, weighted by the
             true temporal distance (the last GOP has no future reference, so it
             falls back to hold and is marked non-causal-tail)

The output is rate-independent because the inputs are clean GT keys, so the
per-frame numbers are computed once and are *not* repeated as five independent
samples.  The Hybrid comparison uses the per-rate PRAF dumps already on disk.

Outputs: data/as4_per_frame.csv, data/as4_summary.json, figures/F-S4_interp.pdf
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper_figures_final_20261210" / "scripts"))
import figstyle as style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from analog_data import FRAMES, SPLITS, key_indices  # noqa: E402
from losses import ssim_per_sample  # noqa: E402

RATES = (100, 200, 300, 400, 500)
Q25_MSE = 10 ** (-2.5)
Q30_MSE = 10 ** (-3.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--systems", default="runs/system_baselines_20261211/data")
    parser.add_argument("--out", default="runs/system_baselines_20261211")
    parser.add_argument("--gop", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    out = Path(args.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scenes = [int(name) for name in SPLITS["test"]]
    clean = np.load(Path(args.cache_root) / "clean.npy", mmap_mode="r")

    rows = []
    for scene in scenes:
        for frame in range(FRAMES):
            if frame % args.gop == 0:
                continue
            prev_key, next_key, next_valid = key_indices(frame, args.gop)
            target = torch.from_numpy(np.array(clean[scene, frame])).float().div_(255.0)
            target = target.view(1, 1, *target.shape).to(device)
            prev_img = torch.from_numpy(np.array(clean[scene, prev_key])).float().div_(255.0)
            next_img = torch.from_numpy(np.array(clean[scene, next_key])).float().div_(255.0)
            prev_img = prev_img.view(1, 1, *prev_img.shape).to(device)
            next_img = next_img.view(1, 1, *next_img.shape).to(device)
            weight = (next_key - frame) / max(next_key - prev_key, 1)
            predictions = {
                "hold": prev_img,
                "linear": weight * prev_img + (1.0 - weight) * next_img,
            }
            for name, prediction in predictions.items():
                mse = float((prediction - target).pow(2).mean())
                ssim = float(ssim_per_sample(prediction, target)[0])
                rows.append({"scene": f"{scene:03d}", "frame": frame, "method": name,
                             "mse": mse, "ssim": ssim,
                             "tail_no_future_key": int(next_valid == 0)})
    with (out / "data" / "as4_per_frame.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def aggregate(mse, ssim):
        mse = np.asarray(mse)
        ssim = np.asarray(ssim)
        mean_mse = float(mse.mean())
        return {
            "n": int(mse.size), "mse_mean": round(mean_mse, 8),
            "ssim_mean": round(float(ssim.mean()), 6),
            "pooled_psnr": round(float(10 * np.log10(1 / mean_mse)), 4),
            "Q25_pct": round(100 * float(((mse <= Q25_MSE) & (ssim >= 0.90)).mean()), 3),
            "Q30_pct": round(100 * float(((mse <= Q30_MSE) & (ssim >= 0.95)).mean()), 3),
            "finite_psnr_mean": round(float((10 * np.log10(1 / mse)).mean()), 4),
        }

    summary = {"scope": "L=5, 2160 analog targets (80/scene), rate-independent by construction",
               "no_analog_input": True, "methods": {}}
    for method in ("hold", "linear"):
        subset = [row for row in rows if row["method"] == method]
        entry = aggregate([row["mse"] for row in subset], [row["ssim"] for row in subset])
        entry["tail_frames"] = sum(row["tail_no_future_key"] for row in subset)
        summary["methods"][method] = entry
        # full-video view: references are GT
        n_ref = len([f for f in range(FRAMES) if f % 5 == 0]) * len(scenes)
        full_ssim = (entry["ssim_mean"] * entry["n"] + n_ref) / (entry["n"] + n_ref)
        summary["methods"][method]["full_video_ssim"] = round(full_ssim, 6)

    # Hybrid comparison (per rate, from the system tables)
    with (Path(args.systems) / "per_rate_detail.csv").open(encoding="utf-8") as handle:
        detail = list(csv.DictReader(handle))
    hybrid = {int(row["rate"]): row for row in detail
              if row["L"] == "5" and row["scope"] == "analog" and row["method"] == "hybrid"}
    summary["hybrid_analog"] = {str(rate): {
        "ssim_mean": float(hybrid[rate]["ssim_mean"]),
        "Q25_pct": float(hybrid[rate]["Q25_pct"]),
        "finite_psnr_mean": float(hybrid[rate]["finite_psnr_mean"]),
    } for rate in RATES}
    summary["note"] = ("the interpolation baselines consume only the GT references, so their "
                       "quality does not depend on the pixel rate and the five rates are not "
                       "independent samples; they are not an advanced VFI upper bound")

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    ax = axes[0]
    for method, label, color, marker in (("hold", "hold-last reference", "#B66B18", "s"),
                                         ("linear", "linear two-reference", "#2458A6", "D")):
        entry = summary["methods"][method]
        ax.axhline(entry["ssim_mean"], linestyle="--", linewidth=1.0, color=color,
                   label=f"{label} (rate-independent)")
    for rate in RATES:
        ax.scatter([rate], [summary["hybrid_analog"][str(rate)]["ssim_mean"]], s=24,
                   color=style.style_of("PRAF")["color"], marker="o", zorder=5,
                   label="Hybrid (PRAF)" if rate == 100 else None)
    ax.set_xlabel("Pixel rate (kSPS)")
    ax.set_ylabel("SSIM on analog targets")
    ax.set_title("(a) Reference-only baselines vs Hybrid", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=5.2)
    ax = axes[1]
    names = ["hold", "linear"]
    values = [summary["methods"][name]["Q25_pct"] for name in names]
    ax.bar(names, values, color=["#B66B18", "#2458A6"], width=0.5)
    hybrid_q25 = [summary["hybrid_analog"][str(r)]["Q25_pct"] for r in RATES]
    ax.text(0.5, max(hybrid_q25) * 0.9,
            f"Hybrid Q25: {min(hybrid_q25):.1f}%-{max(hybrid_q25):.1f}%\n(per rate)",
            ha="center", fontsize=6.5, color=style.style_of("PRAF")["color"])
    ax.set_ylabel("Q25 pass rate (%)")
    ax.set_title("(b) Joint gate", loc="left", fontsize=8)
    fig.tight_layout()
    style.save(fig, out / "figures" / "F-S4_interp")

    (out / "data" / "as4_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary["methods"][k] for k in ("hold", "linear")}, indent=2))


if __name__ == "__main__":
    main()
