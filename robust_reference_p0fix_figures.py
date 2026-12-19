r"""Additional corrected-round figures: true midpoint and fair D-select."""

from __future__ import annotations

import csv
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from robust_reference_digital import beta_path, selected_path
from robust_reference_figures import _float, _read, save, FIG, INDEX
from robust_reference_spec import CLEAN, RUN, SCENES, digital_path, median_ref_path, prior_path, temporal_average_path, temporal_legacy_path, temporal_ref_path


def append_index():
    idxpath = RUN / "figure_index.csv"
    existing = _read(idxpath) if idxpath.exists() else []
    names = {r["figure"] for r in existing}
    existing += [r for r in INDEX if r["figure"] not in names]
    with idxpath.open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=["figure", "png", "pdf", "caption", "data_tables"]); w.writeheader(); w.writerows(existing)
    (RUN / "figures" / "captions.md").write_text("\n\n".join(f"## {x['figure']}\n\n{x['caption']}\n\nData: `{x['data_tables']}`" for x in existing) + "\n", encoding="utf-8")


def temporal_figure():
    sc = np.asarray(SCENES["test"]); clean = np.asarray(np.load(CLEAN, mmap_mode="r")[sc])
    pri = np.asarray(np.load(prior_path("test"), mmap_mode="r")); tc = np.asarray(np.load(temporal_ref_path("test", 10), mmap_mode="r"))
    ta = np.asarray(np.load(temporal_average_path("test", 10), mmap_mode="r")); tl = np.asarray(np.load(temporal_legacy_path("test", 10), mmap_mode="r"))
    # Predefined display rule: interior K with largest MSE reduction corrected vs average.
    best = None
    for local in range(27):
        for k in range(10, 100, 10):
            if k + 1 >= 100: continue
            gt = clean[local, k].astype(np.float32) / 255
            gain = np.mean((ta[local, k].astype(np.float32) / 255 - gt) ** 2) - np.mean((tc[local, k].astype(np.float32) / 255 - gt) ** 2)
            if best is None or gain > best[0]: best = (gain, local, k)
    _, local, k = best
    panels = [("GT", clean[local, k]), (f"A{k-1} SFP left", pri[local, k - 1]), (f"A{k+1} SFP right", pri[local, k + 1]),
              ("T-average", ta[local, k]), ("T-legacy wrong sign", tl[local, k]), ("T-corrected", tc[local, k])]
    fig, axes = plt.subplots(2, 6, figsize=(18, 6.6))
    for j, (lab, img) in enumerate(panels):
        ps = 10 * np.log10(1 / max(np.mean(((img.astype(np.float32) / 255 - clean[local, k].astype(np.float32) / 255) ** 2)), 1e-12)) if j else None
        axes[0, j].imshow(img, cmap="gray", vmin=0, vmax=255); axes[0, j].axis("off")
        axes[0, j].set_title(lab + (f"\n{ps:.2f} dB" if ps is not None else ""), fontsize=9)
        roi = (slice(24, 112), slice(96, 184))
        axes[1, j].imshow(img[roi], cmap="gray", vmin=0, vmax=255, interpolation="nearest"); axes[1, j].axis("off"); axes[1, j].set_title("ROI", fontsize=8)
    fig.suptitle(f"F-FIX1  True midpoint restoration: scene {243+local}, K frame {k}; T-average vs legacy vs corrected (GT display only)")
    fig.tight_layout()
    save(fig, "F-FIX1_temporal_midpoint_comparison",
         "Predefined post-hoc display: K slot with largest corrected-vs-average MSE reduction. T uses only legal A neighbours' SFP; legacy wrong-sign is diagnostic and excluded.", "restoration_ablation.csv; configs/val_calibration.json")


def digital_figures():
    rows = {r["rate_mbps"]: r for r in _read(RUN / "digital_select_test.csv")}
    rates = ["1", "2", "3", "4"]; x = np.arange(4); w = .26
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for j, (prefix, lab, c) in enumerate((("raw_all_pooled_psnr", "D-id raw", "#9e9e9e"), ("median3_all_pooled_psnr", "D-med median3", "#4c78a8"), ("B4_all_pooled_psnr", "B4 D-select", "#54a24b"))):
        vals = [float(rows[r][prefix]) for r in rates]; ax.bar(x + (j - 1) * w, vals, w, label=lab, color=c)
        for xi, v in zip(x + (j - 1) * w, vals): ax.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(["1 Mbps", "2 Mbps", "3 Mbps", "4 Mbps"]); ax.set_ylabel("Complete pure-digital pooled PSNR (dB)")
    ax.set_title("F-FIX2  Fair digital baselines on test (2700 frames/rate)"); ax.grid(axis="y", alpha=.25); ax.legend()
    fig.tight_layout(); save(fig, "F-FIX2_digital_selector_summary", "Pure-digital test PSNR for raw, median3, and val-frozen D-select B4. 1M uses frame-adaptive beta; 2/3/4M use fixed median3.", "digital_select_test.csv")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for split, c in (("val", "#4c78a8"), ("test", "#f58518")):
        b = np.load(beta_path(split, "1M")).ravel(); ax.hist(b, bins=24, density=True, alpha=.55, color=c, label=f"{split} (mean {b.mean():.3f})")
    ax.set_xlabel("Frozen 1 Mbps receiver-only beta (0=raw, 1=median3)"); ax.set_ylabel("Density"); ax.set_title("F-FIX2b  D-select beta distribution"); ax.legend(); ax.grid(alpha=.25)
    fig.tight_layout(); save(fig, "F-FIX2b_beta_distribution", "Receiver-visible val-fitted beta distribution for 1 Mbps; test uses the frozen model, no test-label tuning.", "configs/digital_select.json; digital_select_test.csv")


def digital_worst_example():
    sc = np.asarray(SCENES["test"]); clean = np.asarray(np.load(CLEAN, mmap_mode="r")[sc]).reshape(-1, 240, 320)
    D = np.asarray(np.load(digital_path("test", "1M"))).reshape(-1, 240, 320); M = np.asarray(np.load(median_ref_path("test", "1M"))).reshape(-1, 240, 320); Q = np.asarray(np.load(selected_path("test", "1M"))).reshape(-1, 240, 320)
    beta = np.load(beta_path("test", "1M")).reshape(-1)
    gain = -10 * np.log10(np.mean((Q.astype(np.float32) / 255 - clean.astype(np.float32) / 255) ** 2, axis=(1, 2))) - (-10 * np.log10(np.mean((D.astype(np.float32) / 255 - clean.astype(np.float32) / 255) ** 2, axis=(1, 2))))
    # Predefined honest failure case: worst B4-vs-raw per-frame PSNR change on 1 Mbps test.
    worst = int(np.argmin(gain)); local, frame = worst // 100, worst % 100
    panels = [("GT", clean[worst]), ("Raw D", D[worst]), ("Median3", M[worst]), ("B4 D-select", Q[worst])]
    fig, axes = plt.subplots(3, 4, figsize=(13, 10))
    for j, (lab, img) in enumerate(panels):
        _mse = float(np.mean((img.astype(np.float32) / 255 - clean[worst].astype(np.float32) / 255) ** 2))
        pstext = "inf (lossless GT)" if _mse == 0 else f"{10 * np.log10(1 / _mse):.2f} dB"
        axes[0, j].imshow(img, cmap="gray", vmin=0, vmax=255); axes[0, j].axis("off"); axes[0, j].set_title(f"{lab}\n{pstext}", fontsize=9)
        err = np.abs(img.astype(np.float32) - clean[worst].astype(np.float32)); axes[1, j].imshow(err, cmap="inferno", vmin=0, vmax=64); axes[1, j].axis("off"); axes[1, j].set_title("abs error (clip 64)", fontsize=8)
        axes[2, j].imshow(err[80:144, 128:192], cmap="inferno", vmin=0, vmax=64, interpolation="nearest"); axes[2, j].axis("off"); axes[2, j].set_title("64x64 error ROI", fontsize=8)
    fig.suptitle(f"F-FIX3  D-select worst failure on 1M test: scene {243+local}, frame {frame}, beta={beta[worst]:.3f}, B4-raw={gain[worst]:.3f} dB")
    fig.tight_layout(); save(fig, "F-FIX3_digital_worst_failure", "Predefined post-hoc worst B4-vs-raw per-frame PSNR change on 1 Mbps test; shows raw/median/B4 and error maps. B4 wins pooled overall but loses some frames.", "digital_select_test.csv; per_frame.csv.gz")


if __name__ == "__main__":
    temporal_figure(); digital_figures(); digital_worst_example(); append_index()
