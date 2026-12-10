r"""A2: qualitative panels for the L=5 main experiment.

Plan: docs/PAPER_FIGURE_EXPERIMENT_PLAN.md, task A2 (qualitative figures).

Selection rule is fixed before looking at the images:
  * score(t) = mean over the five rates of (PRAF PSNR - SFP24k PSNR), from the
    A2 per-frame dumps;
  * "median" sample = the (scene, frame) whose score is closest to the median;
  * "low" sample = the (scene, frame) with the smallest score (a failure case);
  * both are shared across the five rates (same content, same ROI).
ROI = the 160x160 window with the largest GT gradient energy, computed from the
clean frame and identical for every panel.

Runs PRAF and SFP24k once per (sample, rate) -- 20 forward passes in total.

Outputs: figures/qualitative.{png,pdf}, qualitative.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from analog_data import AnalogWindowDataset, analog_collate
from analog_models import build_analog_model

RATES = (100, 200, 300, 400, 500)
ROI = 160


def load_scores(path: Path) -> dict[tuple, float]:
    """Per-frame (PRAF - SFP24k) gain from the joined A2 table."""
    scores = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            scores[(row["scene"], int(row["frame"]), int(row["rate"]))] = (
                float(row["praf_psnr"]) - float(row["sfp24k_psnr"])
            )
    return scores


def pick_frames(scores: dict[tuple, float]) -> dict[tuple[str, int], str]:
    per_frame: dict[tuple[str, int], list[float]] = {}
    for (scene, frame, _), value in scores.items():
        per_frame.setdefault((scene, frame), []).append(value)
    means = {key: float(np.mean(values)) for key, values in per_frame.items()}
    ordered = sorted(means.items(), key=lambda item: item[1])
    median_index = len(ordered) // 2
    return {"median": ordered[median_index][0], "low": ordered[0][0]}, means


def best_roi(clean: np.ndarray) -> tuple[int, int]:
    image = torch.from_numpy(clean.astype(np.float32)).view(1, 1, *clean.shape)
    kernel = torch.tensor([[[[-1.0, 0, 1.0], [-2.0, 0, 2.0], [-1.0, 0, 1.0]]]])
    grad = F.conv2d(image, kernel, padding=1).abs() + F.conv2d(
        image, kernel.transpose(-1, -2), padding=1
    ).abs()
    integral = F.avg_pool2d(grad, ROI, stride=1)
    index = int(integral.view(-1).argmax())
    height, width = integral.shape[-2:]
    top, left = divmod(index, width)
    return top, left


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dumps", default="paper_out/20261210/A2/dumps")
    parser.add_argument("--table", default="paper_out/20261210/A2/data.csv")
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--restored-root", default="data/analog_restored")
    parser.add_argument("--warped-root", default="data/analog_warped")
    parser.add_argument("--praf", default="runs/analog_burstk6_base64_48k_ssim_v1/best_ema.pt")
    parser.add_argument("--sfp", default="runs/analog_nafnet_24k_fft_v1/best.pt")
    parser.add_argument("--gop", type=int, default=5)
    parser.add_argument("--out", default="paper_out/20261210/A2")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (Path(args.out) / "figures").mkdir(parents=True, exist_ok=True)

    scores = load_scores(Path(args.table))
    picks, means = pick_frames(scores)
    print(f"picked {picks}")

    praf = build_analog_model("burstk", base=64, num_neighbors=6, num_keys=2).to(device)
    praf.load_state_dict(torch.load(args.praf, map_location=device, weights_only=False)["model"])
    praf.eval()
    sfp = build_analog_model("nafnet", base=32).to(device)
    sfp.load_state_dict(torch.load(args.sfp, map_location=device, weights_only=False)["model"])
    sfp.eval()

    names = {"raw": "Raw received", "sfp": "SFP 24k+FFT", "praf": "PRAF", "gt": "Ground truth"}
    panels: dict = {}
    for sample, (scene, frame) in picks.items():
        panels[sample] = {}
        for rate in RATES:
            dataset = AnalogWindowDataset(
                split="test", rates=[rate], gop=args.gop, crop_size=0, train=False,
                cache_root=args.cache_root, restored_root=args.restored_root,
                warped_root=args.warped_root, neighbor_offsets=(-3, -2, -1, 1, 2, 3),
                prealigned=True, preload=False,
            )
            index = next(
                position for position, record in enumerate(dataset.records)
                if record[0] == scene and record[2] == frame
            )
            batch = analog_collate([dataset[index]])
            noisy = batch["noisy"].to(device).float().div_(255.0)
            clean = batch["clean"].to(device).float().div_(255.0)
            prior = batch["prior"].to(device).float().div_(255.0)
            neighbors = batch["neighbors"].to(device).float().div_(255.0)
            keys = batch["keys"].to(device).float().div_(255.0)
            meta = batch["meta"].to(device)
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                                 enabled=device.type == "cuda"):
                praf_image = praf(noisy, neighbors, keys, meta, prior=prior)["restored"]
                sfp_image = sfp(noisy)["restored"]
            images = {
                "raw": noisy[0, 0].float().cpu().numpy(),
                "sfp": sfp_image[0, 0].float().cpu().numpy(),
                "praf": praf_image[0, 0].float().cpu().numpy(),
                "gt": clean[0, 0].float().cpu().numpy(),
            }
            clean_np = (images["gt"] * 255).round().astype(np.uint8)
            top, left = best_roi(clean_np)
            stats = {}
            for name, image in images.items():
                if name == "gt":
                    stats[name] = {"psnr": None}  # reference, not a measurement
                    continue
                mse = float(np.mean((image - images["gt"]) ** 2)) or 1e-10
                stats[name] = {"psnr": round(10 * np.log10(1 / mse), 2)}
            panels[sample][str(rate)] = {
                "scene": scene, "frame": frame, "roi": [top, left, ROI],
                **stats,
            }
            panels[sample][str(rate)]["images"] = {
                name: image[top:top + ROI, left:left + ROI].copy() for name, image in images.items()
            }
            print(f"{sample} {rate} kSPS: " + " ".join(f"{k}={v['psnr']}" for k, v in stats.items()),
                  flush=True)

    # --- figure: rows = samples, columns = systems, only 100 and 500 kSPS shown
    shown_rates = (100, 500)
    fig, axes = plt.subplots(
        len(picks) * len(shown_rates), 4,
        figsize=(11.0, 3.0 * len(picks) * len(shown_rates)),
    )
    row = 0
    for sample in ("median", "low"):
        for rate in shown_rates:
            entry = panels[sample][str(rate)]
            for column, name in enumerate(("raw", "sfp", "praf", "gt")):
                ax = axes[row, column]
                ax.imshow(entry["images"][name], cmap="gray", vmin=0, vmax=1)
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(names[name], fontsize=9)
                if column == 0:
                    ax.set_ylabel(f"{sample}, {rate} kSPS", fontsize=8)
                psnr_value = entry[name]["psnr"]
                caption = "GT" if psnr_value is None else f"{psnr_value:.2f} dB"
                ax.text(0.02, 0.97, caption, transform=ax.transAxes,
                        fontsize=7.5, va="top", color="white",
                        bbox=dict(facecolor="black", alpha=0.55, pad=1.5, linewidth=0))
            row += 1
    fig.suptitle(
        f"Qualitative ROIs, L=5, scene {picks['median'][0]} / frame {picks['median'][1]} "
        f"(median) and {picks['low'][0]} / {picks['low'][1]} (lowest gain)",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for suffix in ("png", "pdf"):
        fig.savefig(Path(args.out) / "figures" / f"qualitative.{suffix}", dpi=200,
                    bbox_inches="tight")
    plt.close(fig)

    payload = {
        "selection_rule": "median / lowest mean(PRAF - SFP24k) over the five rates; "
                          "ROI = 160x160 max GT gradient window; fixed before rendering",
        "picks": {key: {"scene": value[0], "frame": value[1]} for key, value in picks.items()},
        "panel_scores": {
            sample: {rate: {k: v for k, v in entry.items() if k != "images"}
                     for rate, entry in by_rate.items()}
            for sample, by_rate in panels.items()
        },
    }
    (Path(args.out) / "qualitative.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("wrote qualitative.json and figures/qualitative.png")


if __name__ == "__main__":
    main()
