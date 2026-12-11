r"""System-level figures: F-S1 (ratio-quality-payload), F-S2 (L=5 by rate),
F-S3 (qualitative relabel).

Rules from PAPER_FIGURE_PRESENTATION_STANDARD.md: physical x, no line across an
unmeasured strategy gap (the two 0% baselines are separate points, the 100% GT
endpoint is a separate marker), exact GT metrics carry no CI, payload is a
definition (75 KiB per 8-bit frame).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper_figures_final_20261210" / "scripts"))
import figstyle as style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

DATA = Path("runs/system_baselines_20261211/data")
FIGS = Path("runs/system_baselines_20261211/figures")
RATES = (100, 200, 300, 400, 500)


def write_csv(name: str, rows: list[dict]) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with (DATA / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)


def load_methods() -> dict:
    summary = json.loads((DATA / "summary.json").read_text(encoding="utf-8"))
    return summary["methods"]


def f_s1() -> None:
    methods = load_methods()
    ratios = [("raw", 0), ("sfp", 0), ("hybrid", 5), ("hybrid", 10), ("hybrid", 20),
              ("gt", 100)]
    points = []
    for method, ratio in ratios:
        if method == "hybrid":
            L = {5: 20, 10: 10, 20: 5}[ratio]
            key = f"hybrid_L{L}_full"
        else:
            key = f"{method}_L5_full" if method in ("raw", "sfp") else "gt_L5_full"
        entry = methods[key]
        points.append({"method": method, "ratio": ratio, "entry": entry})

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5))
    ax = axes[0]
    hybrid = [p for p in points if p["method"] == "hybrid"]
    ax.plot([p["ratio"] for p in hybrid], [p["entry"]["ssim_mean"] for p in hybrid],
            marker="o", color=style.style_of("PRAF")["color"], markersize=3.5,
            linewidth=1.2, label="Hybrid (PRAF + GT refs)")
    raw = next(p for p in points if p["method"] == "raw")
    sfp = next(p for p in points if p["method"] == "sfp")
    gt = next(p for p in points if p["method"] == "gt")
    ax.errorbar([-0.8], [raw["entry"]["ssim_mean"]], fmt="s", color=style.style_of("Raw")["color"],
                markersize=4, label="Pure Analog (0%)")
    ax.errorbar([0.8], [sfp["entry"]["ssim_mean"]], fmt="^", color=style.style_of("SFP")["color"],
                markersize=4, label="Analog + SFP (0%)")
    ax.errorbar([100], [gt["entry"]["ssim_mean"]], fmt="*", color=style.style_of("GT-oracle")["color"],
                markersize=7, label="Ideal Digital (100%)")
    ax.set_xlim(-6, 106)
    ax.set_xlabel("Digital reference frames (%)")
    ax.set_ylabel("Full-video SSIM")
    ax.set_title("(a) Full-video SSIM", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=4.8, loc="lower right")

    ax = axes[1]
    for gate, marker, linestyle in (("Q25_pct", "o", "-"), ("Q30_pct", "s", "--")):
        ax.plot([p["ratio"] for p in hybrid], [p["entry"][gate] for p in hybrid],
                marker=marker, linestyle=linestyle, color=style.style_of("PRAF")["color"],
                markersize=3, linewidth=1.1, label=gate.replace("_pct", ""))
    for point, dx in ((raw, -0.8), (sfp, 0.8), (gt, 0)):
        ax.scatter([point["ratio"] + dx], [point["entry"]["Q25_pct"]],
                   marker="s" if point is raw else ("^" if point is sfp else "*"),
                   s=40 if point is not gt else 70,
                   color=style.style_of({"raw": "Raw", "sfp": "SFP", "gt": "GT-oracle"}[point["method"]])["color"],
                   zorder=5)
        ax.scatter([point["ratio"] + dx], [point["entry"]["Q30_pct"]], marker="o", s=14,
                   color=style.style_of({"raw": "Raw", "sfp": "SFP", "gt": "GT-oracle"}[point["method"]])["color"],
                   zorder=5)
    ax.set_xlim(-6, 106)
    ax.set_xlabel("Digital reference frames (%)")
    ax.set_ylabel("Joint gate pass rate (%)")
    ax.set_title("(b) Q25 / Q30", loc="left", fontsize=8)
    ax.set_ylim(-5, 105)
    ax.legend(frameon=False, fontsize=6, loc="center right")

    ax = axes[2]
    payload = list(csv.DictReader((DATA / "payload.csv").open(encoding="utf-8")))
    xs = [float(row["reference_ratio_pct"]) for row in payload]
    ys = [float(row["payload_per_100_frames_kib"]) for row in payload]
    order = np.argsort(xs)
    ax.plot(np.array(xs)[order], np.array(ys)[order], linestyle=":", linewidth=0.9,
            color="0.5", label="definition 75 KiB/frame")
    for row, x, y in zip(payload, xs, ys):
        color = ("#586779" if row["L"] == "analog-only" else
                 "#7052A0" if row["L"] in ("5", "10", "20") else "#3E8E41")
        ax.scatter([x], [y], s=28, color=color, zorder=5)
    ax.set_xlim(-6, 106)
    ax.set_xlabel("Digital reference frames (%)")
    ax.set_ylabel("Digital payload (KiB / 100 frames)")
    ax.set_title("(c) Uncompressed 8-bit payload", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=5.5)
    fig.tight_layout()
    style.save(fig, FIGS / "F-S1_ratio_quality")

    rows = []
    for point in points:
        entry = point["entry"]
        rows.append({"figure": "F-S1", "method": point["method"],
                     "reference_ratio_pct": point["ratio"], "n": entry["n"],
                     "ssim": entry["ssim_mean"], "mse": entry["mse_mean"],
                     "pooled_psnr": entry["pooled_psnr"], "Q25_pct": entry["Q25_pct"],
                     "Q30_pct": entry["Q30_pct"], "is_lossless": entry["is_lossless"]})
    for row in payload:
        rows.append({"figure": "F-S1c", "method": f"payload_L{row['L']}",
                     "reference_ratio_pct": float(row["reference_ratio_pct"]),
                     "payload_per_100_frames_kib": float(row["payload_per_100_frames_kib"]),
                     "reduction_vs_full_digital_pct": float(row["reduction_vs_full_digital_pct"])})
    write_csv("F-S1_points.csv", rows)


def f_s2() -> None:
    detail = list(csv.DictReader((DATA / "per_rate_detail.csv").open(encoding="utf-8")))
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5))
    series = [("raw", "Pure Analog", "Raw"), ("sfp", "Analog + SFP", "SFP"),
              ("hybrid", "Hybrid (L=5)", "PRAF"), ("gt", "Ideal Digital", "GT-oracle")]
    for ax, metric, ylabel, title in (
        (axes[0], "ssim_mean", "Full-video SSIM", "(a) SSIM"),
        (axes[1], "Q25_pct", "Q25 pass rate (%)", "(b) Q25"),
        (axes[2], "mse_mean", "Mean MSE", "(c) Mean MSE"),
    ):
        for method, label, palette in series:
            values = []
            for rate in RATES:
                entry = next(row for row in detail if int(row["rate"]) == rate
                             and row["L"] == "5" and row["scope"] == "full"
                             and row["method"] == method)
                values.append(float(entry[metric]))
            row = style.style_of(palette)
            ax.plot(RATES, values, marker=row["marker"], linestyle=row["linestyle"],
                    color=row["color"], markersize=3, label=label)
        ax.set_xlabel("Pixel rate (kSPS)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=8)
    axes[0].legend(frameon=False, fontsize=5)
    axes[2].set_yscale("linear")
    fig.tight_layout()
    style.save(fig, FIGS / "F-S2_rate_quality")

    rows = []
    for method, label, _ in series:
        for rate in RATES:
            entry = next(row for row in detail if int(row["rate"]) == rate
                         and row["L"] == "5" and row["scope"] == "full"
                         and row["method"] == method)
            rows.append({"figure": "F-S2", "method": method, "display": label,
                         "rate_ksps": rate, "n": entry["n"], "ssim": entry["ssim_mean"],
                         "mse": entry["mse_mean"], "Q25_pct": entry["Q25_pct"],
                         "pooled_psnr": entry["pooled_psnr"]})
    write_csv("F-S2_points.csv", rows)


def f_s3() -> None:
    """Relabel the round-1 qualitative samples: Raw / Analog+SFP / Hybrid / GT."""
    import torch
    from torch.utils.data import DataLoader

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from analog_data import AnalogWindowDataset, analog_collate  # noqa: E402
    from analog_models import build_analog_model  # noqa: E402

    qualitative = json.loads(
        Path("runs/paper_figures_20261210/A2/qualitative.json").read_text(encoding="utf-8"))
    picks = qualitative["picks"]
    roi_of = {rate: panel["roi"] for rate, panel in qualitative["panel_scores"]["median"].items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    praf = build_analog_model("burstk", base=64, num_neighbors=6, num_keys=2).to(device)
    praf.load_state_dict(torch.load("runs/analog_burstk6_base64_48k_ssim_v1/best_ema.pt",
                                    map_location=device, weights_only=False)["model"])
    praf.eval()
    sfp = build_analog_model("nafnet", base=32).to(device)
    sfp.load_state_dict(torch.load("runs/analog_nafnet_24k_fft_v1/best.pt",
                                   map_location=device, weights_only=False)["model"])
    sfp.eval()

    labels = {"raw": "Pure Analog (Raw)", "sfp": "Analog + SFP",
              "praf": "Hybrid (PRAF)", "gt": "Ideal Digital (GT)"}
    rates = (100, 500)
    fig, axes = plt.subplots(len(picks) * len(rates), 4,
                             figsize=(7.16, 1.85 * len(picks) * len(rates)))
    row = 0
    manifest = []
    for sample in ("median", "low"):
        scene, frame = picks[sample]["scene"], picks[sample]["frame"]
        for rate in rates:
            dataset = AnalogWindowDataset(
                split="test", rates=[rate], gop=5, crop_size=0, train=False,
                cache_root="data/analog_cache", restored_root="data/analog_restored",
                warped_root="data/analog_warped", neighbor_offsets=(-3, -2, -1, 1, 2, 3),
                prealigned=True, preload=False)
            index = next(position for position, record in enumerate(dataset.records)
                         if record[0] == scene and record[2] == frame)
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
            images = {"raw": noisy[0, 0].float().cpu().numpy(),
                      "sfp": sfp_image[0, 0].float().cpu().numpy(),
                      "praf": praf_image[0, 0].float().cpu().numpy(),
                      "gt": clean[0, 0].float().cpu().numpy()}
            top, left, side = roi_of[str(rate)]
            for column, name in enumerate(("raw", "sfp", "praf", "gt")):
                ax = axes[row, column]
                ax.imshow(images[name][top:top + side, left:left + side], cmap="gray",
                          vmin=0, vmax=1)
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(labels[name], fontsize=7)
                if column == 0:
                    ax.set_ylabel(f"{sample}, {rate} kSPS", fontsize=6.5)
                mse = float(np.mean((images[name] - images["gt"]) ** 2))
                caption = "GT" if mse <= 0 else f"{10 * np.log10(1 / mse):.1f} dB"
                ax.text(0.02, 0.97, caption, transform=ax.transAxes, fontsize=5.8,
                        va="top", color="white",
                        bbox=dict(facecolor="black", alpha=0.55, pad=1.2, linewidth=0))
            manifest.append({"sample": sample, "scene": scene, "frame": frame, "rate": rate,
                             "roi": [top, left, side], "source": "round-1 A2 selection"})
            row += 1
    fig.suptitle("System-level qualitative comparison at analog-target times "
                 "(not a closed-loop transmission of every system)", fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    style.save(fig, FIGS / "F-S3_qualitative")
    (DATA / "F-S3_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                             encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default=None, choices=("S1", "S2", "S3"))
    args = parser.parse_args()
    FIGS.mkdir(parents=True, exist_ok=True)
    style.apply()
    if args.only in (None, "S1"):
        f_s1()
    if args.only in (None, "S2"):
        f_s2()
    if args.only in (None, "S3"):
        f_s3()
    print("system figures done")


if __name__ == "__main__":
    main()

