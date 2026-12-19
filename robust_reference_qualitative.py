r"""Predefined post-hoc qualitative cases and ROI display (GT never an input)."""

from __future__ import annotations

import csv
import gzip
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from robust_reference_build import write_json
from robust_reference_features import feature_path
from robust_reference_spec import (
    CLEAN, DATA, RUN, SCENES, digital_path, median_ref_path, praf_pred_path,
    restored_ref_path, sfp_eval_path, temporal_ref_path,
)


def read_gz(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


def main():
    rows = read_gz(RUN / "per_frame.csv.gz")
    main = [r for r in rows if r["cfg"] == "3M_L10" and r["is_reference"] == "0"]
    byarm = {a: {(r["scene"], int(r["frame"])): float(r["psnr"]) for r in main if r["arm"] == a}
             for a in ("H0_D+PRAF(D)", "H4_R+PRAF(R)", "H1_D+gate(PRAF(D))", "H5_R+gate(PRAF(R))")}
    keys = sorted(byarm["H0_D+PRAF(D)"])
    gains = np.array([byarm["H4_R+PRAF(R)"][k] - byarm["H0_D+PRAF(D)"][k] for k in keys])
    order = np.argsort(gains)
    z = np.load(feature_path("test", "3M", 10, "D"))
    sync_score = z["sync_false_sum"] + z["predicted_rows_sum"]
    sync_idx = int(np.argmax(sync_score))
    clean = np.asarray(np.load(CLEAN, mmap_mode="r")[np.asarray(SCENES["test"])])
    D = np.asarray(np.load(digital_path("test", "3M")))
    # High-quality reference selection is post-hoc display only.
    ref_ss = []
    for sc_off in range(27):
        for f in range(100):
            if f % 10 == 0:
                continue
            pk = (f // 10) * 10; nk = min(((f // 10) + 1) * 10, 90)
            # use digital vs GT SSIM via PSNR proxy to avoid extra torch call
            val = float(np.mean((D[sc_off, pk].astype(np.float32) - clean[sc_off, pk]) ** 2) +
                        np.mean((D[sc_off, nk].astype(np.float32) - clean[sc_off, nk]) ** 2))
            ref_ss.append(val)
    hq_idx = int(np.argmin(ref_ss))
    # Low temporal-confidence proxy from the archived K diagnostics.
    dpath = DATA / "reference_restored" / "test" / "T_L10_diagnostics.csv"
    with dpath.open(encoding="utf-8", newline="") as h:
        dr = [r for r in csv.DictReader(h) if r["mode"].startswith("two_sided") and r["mean_confidence"]]
    worst = min(dr, key=lambda r: float(r["mean_confidence"]))
    occl_scene = int(worst["scene"]); occl_key = int(worst["key_frame"])
    occl_frame = occl_key + 1 if occl_key + 1 < 100 and (occl_key + 1) % 10 != 0 else occl_key - 1
    cases = [
        ("median_H4_gain", "median H4-vs-H0 PSNR gain", keys[int(order[len(order)//2])]),
        ("worst_H4_gain", "minimum H4-vs-H0 PSNR gain", keys[int(order[0])]),
        ("sync_abnormal", "maximum received row-sync/predicted-row diagnostics at adjacent refs", keys[sync_idx]),
        ("high_quality_ref", "lowest mean D-vs-GT MSE at adjacent refs (display selection only)", keys[hq_idx]),
        ("boundary_single_sided", "first A frame: boundary, only the future A1 legal", ("243", 1)),
        ("low_temporal_confidence", "lowest mean temporal-prior FB confidence (occlusion/motion proxy, not GT occlusion)", (f"{occl_scene:03d}", occl_frame)),
    ]
    S = np.asarray(np.load(sfp_eval_path("test"), mmap_mode="r"))
    raw = np.asarray(np.load("data/multi_channel_cache/noisy_att_r300_a090.npy", mmap_mode="r")[243:270])
    P_D = np.asarray(np.load(praf_pred_path("test", "3M", 10, "D"), mmap_mode="r"))
    P_R = np.asarray(np.load(praf_pred_path("test", "3M", 10, "R"), mmap_mode="r"))
    D1 = np.asarray(np.load(median_ref_path("test", "3M")))
    manifest = {"selection_scope": "27 test scenes, 300 kSPS analog/90 dB, measured 3 Mbps/90 dB, L=10, A frames",
                "gt_use": "display, scoring and post-hoc selection only; never inference input",
                "roi_rule": "64x64 window maximizing H4-vs-H0 squared-error reduction over GT, smoothing 15x15; fixed ROI per case",
                "note": "D and D1 at A are offline diagnostics only and are not shown as candidate inputs; H0/H4 use only legal K/A observations.",
                "cases": []}
    # Append to existing quantitative index if present.
    idxpath = RUN / "figure_index.csv"
    index_rows = []
    if idxpath.exists():
        with idxpath.open(encoding="utf-8", newline="") as h:
            index_rows = list(csv.DictReader(h))
    for ci, (name, rule, (scene, frame)) in enumerate(cases):
        li = int(scene) - 243
        gt = clean[li, frame].astype(np.float32); h0 = P_D[li, frame]; h4 = P_R[li, frame]
        sse_reduction = (h0 - gt / 255.0) ** 2 - (h4 - gt / 255.0) ** 2
        score = cv2.boxFilter(sse_reduction.astype(np.float32), -1, (15, 15))
        y, x = np.unravel_index(int(np.argmax(score)), score.shape)
        y0 = int(np.clip(y - 32, 0, 240 - 64)); x0 = int(np.clip(x - 32, 0, 320 - 64))
        roi = (slice(y0, y0 + 64), slice(x0, x0 + 64))
        rec = {"case": name, "selection_rule": rule, "scene": scene, "frame": frame,
               "is_reference": 0, "roi_xywh": [x0, y0, 64, 64],
               "metrics": {"raw_psnr": float(byarm["H0_D+PRAF(D)"][(scene, frame)]),  # placeholder overwritten below
                           "H0_psnr": byarm["H0_D+PRAF(D)"][(scene, frame)], "H4_psnr": byarm["H4_R+PRAF(R)"][(scene, frame)],
                           "H1_psnr": byarm["H1_D+gate(PRAF(D))"][(scene, frame)], "H5_psnr": byarm["H5_R+gate(PRAF(R))"][(scene, frame)]}}
        # get raw/SFP/D/D1 from per-frame rows directly
        lookup = {(r["arm"], r["scene"], int(r["frame"])): float(r["psnr"]) for r in main}
        rec["metrics"]["raw_psnr"] = lookup[("B0_pure_analog_raw", scene, frame)]
        rec["metrics"]["sfp_psnr"] = lookup[("B1_analog_sfp_fp32", scene, frame)]
        rec["metrics"]["D_psnr"] = lookup[("B2_pure_digital_D", scene, frame)]
        rec["metrics"]["D1_psnr"] = lookup[("B3_pure_digital_D1median", scene, frame)]
        manifest["cases"].append(rec)
        panels = [("GT", gt), ("Analog Raw", raw[li, frame]), ("Analog SFP", S[li, frame] * 255.0),
                  ("H0: D+PRAF(D)", h0 * 255.0), ("H4: R+PRAF(R)", h4 * 255.0)]
        fig, axes = plt.subplots(2, 6, figsize=(18, 6.9), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1, 1.05]})
        for j, (lab, img) in enumerate(panels):
            axes[0, j].imshow(img, cmap="gray", vmin=0, vmax=255); axes[0, j].axis("off")
            axes[0, j].set_title(lab, fontsize=9)
            axes[1, j].imshow(img[roi], cmap="gray", vmin=0, vmax=255, interpolation="nearest"); axes[1, j].axis("off")
            axes[1, j].set_title("ROI 64x64", fontsize=8)
        axes[0, 5].axis("off"); axes[1, 5].axis("off")
        axes[0, 5].text(0.0, 0.92, f"Case: {name}\nscene {scene}, frame {frame}\nROI x,y={x0},{y0}\n\n"
                        f"Raw {rec['metrics']['raw_psnr']:.2f} dB\nSFP {rec['metrics']['sfp_psnr']:.2f} dB\n"
                        f"D {rec['metrics']['D_psnr']:.2f} dB\nD1 {rec['metrics']['D1_psnr']:.2f} dB\n"
                        f"H0 {rec['metrics']['H0_psnr']:.2f} dB\nH4 {rec['metrics']['H4_psnr']:.2f} dB\n"
                        f"H5 {rec['metrics']['H5_psnr']:.2f} dB", va="top", fontsize=9)
        fig.suptitle(f"F-RR7.{ci+1}  {rule}", fontsize=11)
        fig.tight_layout()
        stem = f"F-RR7_{ci+1}_{name}"
        fig.savefig(RUN / "figures" / f"{stem}.png", dpi=140, bbox_inches="tight")
        fig.savefig(RUN / "figures" / f"{stem}.pdf", bbox_inches="tight"); plt.close(fig)
        index_rows.append({"figure": stem, "png": f"figures/{stem}.png", "pdf": f"figures/{stem}.pdf",
                           "caption": f"{rule}; scene {scene} frame {frame}; GT shown for evaluation only.",
                           "data_tables": "per_frame.csv.gz; figures/F-RR7_qualitative_manifest.json"})
        print("qualitative", stem, rec["metrics"], "ROI", x0, y0, flush=True)
    write_json(RUN / "figures" / "F-RR7_qualitative_manifest.json", manifest)
    with idxpath.open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=["figure", "png", "pdf", "caption", "data_tables"]); w.writeheader(); w.writerows(index_rows)
    with (RUN / "figures" / "captions.md").open("w", encoding="utf-8") as h:
        h.write("\n\n".join(f"## {x['figure']}\n\n{x['caption']}\n\nData: `{x['data_tables']}`" for x in index_rows) + "\n")


if __name__ == "__main__":
    main()
