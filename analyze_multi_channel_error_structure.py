r"""D2: error-structure analysis of the restored frames (§6 D2).

For a fixed test subset (scenes 243-246, all non-reference frames at L=10, i.e. 360
frames per condition) this measures, for Raw / SFP / PRAF:

* horizontal and vertical lag-1 correlation of the residual (the link's row-wise
  memory shows up here);
* row-mean residual SD in grey levels (the per-group calibration / row-band
  structure);
* grey-bin mean bias (8 bins of 32 grey levels, the tone-dependent offset);
* low- and high-frequency residual RMSE (5x5 box split);
* temporal-difference error: ``|(pred_t - pred_{t-1}) - (gt_t - gt_{t-1})|`` over
  consecutive pairs inside a scene.

The definitions follow the upstream ``hybrid_receive`` attenuation analysis; the
subset recomputation is reported as such and is not spliced onto the upstream
full-270-scene numbers.

Usage::

    python analyze_multi_channel_error_structure.py `
      --sfp runs/attenuation_300ksps_20261213/a1_sfp_24k/best.pt `
      --praf runs/attenuation_300ksps_20261213/a1_praf_ssim/best_ema.pt `
      --out runs/attenuation_300ksps_20261213/metrics/error_structure_a1.json
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from analog_models import build_analog_model
from multi_channel_data import MultiChannelDataset, analog_noisy_overrides
from multi_channel_spec import ATT_CONDITIONS, condition

SCENES = (243, 244, 245, 246)
GREY_EDGES = np.array([0, 32, 64, 96, 128, 160, 192, 224, 256])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sfp", default="runs/attenuation_300ksps_20261213/a1_sfp_24k/best.pt")
    parser.add_argument("--praf", default="", help="PRAF checkpoint; empty = raw+SFP only (no reference cache needed)")
    parser.add_argument("--sfp-base", type=int, default=32)
    parser.add_argument("--praf-base", type=int, default=64)
    parser.add_argument("--conditions", default=",".join(ATT_CONDITIONS))
    parser.add_argument("--gop", type=int, default=10)
    parser.add_argument("--restored-root", default="data/multi_channel_restored")
    parser.add_argument("--warped-root", default="data/multi_channel_warped")
    parser.add_argument("--analog-cache-root", default="data/analog_cache")
    parser.add_argument("--cache-root", default="data/multi_channel_cache")
    parser.add_argument("--out", required=True)
    parser.add_argument("--csv-out", default=None)
    parser.add_argument("--scene-csv", default=None,
                        help="per-scene mean structure metrics (for the scene bootstrap)")
    parser.add_argument("--scenes", default="243,244,245,246",
                        help="global scene ids, comma separated; default = the fixed 4-scene subset")
    parser.add_argument("--scene-list", default="",
                        help="test-scene cache order (global ids); arrays are indexed by it")
    parser.add_argument("--sfp-meta-gop", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    denominator = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denominator) if denominator > 0 else float("nan")


def structure_metrics(residual: np.ndarray, gt: np.ndarray) -> dict:
    """residual and gt in [0, 1], shape [H, W]."""
    horizontal = correlation(residual[:, :-1], residual[:, 1:])
    vertical = correlation(residual[:-1, :], residual[1:, :])
    row_means = residual.mean(axis=1) * 255.0
    low = F.avg_pool2d(torch.from_numpy(residual)[None, None], 5, 1, 2).numpy()[0, 0]
    high = residual - low
    grey = (gt * 255.0).astype(np.int32)
    bin_bias = {}
    for index in range(len(GREY_EDGES) - 1):
        mask = (grey >= GREY_EDGES[index]) & (grey < GREY_EDGES[index + 1])
        if mask.sum() > 0:
            bin_bias[f"{GREY_EDGES[index]}-{GREY_EDGES[index + 1] - 1}"] = float(
                residual[mask].mean() * 255.0
            )
    return {
        "residual_lag1_horizontal": horizontal,
        "residual_lag1_vertical": vertical,
        "row_mean_error_sd_gray": float(row_means.std()),
        "grey_bin_bias_gray": bin_bias,
        "rmse_low_gray": float(np.sqrt((low ** 2).mean()) * 255.0),
        "rmse_high_gray": float(np.sqrt((high ** 2).mean()) * 255.0),
    }


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    conditions = [part.strip() for part in args.conditions.split(",") if part.strip()]
    sfp_checkpoint = torch.load(args.sfp, map_location=device, weights_only=False)
    praf_checkpoint = torch.load(args.praf, map_location=device, weights_only=False) if args.praf else None
    sfp = build_analog_model("nafnet", base=args.sfp_base).to(device)
    sfp.load_state_dict(sfp_checkpoint["model"])
    sfp.eval()
    praf = None
    if praf_checkpoint is not None:
        praf = build_analog_model("burstk", base=args.praf_base, num_neighbors=6,
                                  num_keys=2).to(device)
        praf.load_state_dict(praf_checkpoint["model"])
        praf.eval()
    methods = ["raw", "sfp"] + (["praf"] if praf is not None else [])

    started = time.perf_counter()
    result = {
        "kind": "error_structure",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "subset": {
            "scenes": [int(x) for x in args.scenes.split(",") if x.strip()],
            "note": "test-scene subset, all non-reference frames at L=%d; recomputed on this "
                    "subset, not the upstream 270-scene table" % args.gop,
        },
        "methods": methods,
        "models": {"sfp": args.sfp, "praf": args.praf},
        "conditions": {},
    }
    rows: list[dict] = []
    scene_rows: list[dict] = []
    for cid in conditions:
        dataset = MultiChannelDataset(
            split="test", conditions=[cid], gop=args.gop, crop_size=0, train=False,
            cache_root=args.cache_root,
            noisy_paths=analog_noisy_overrides([cid], args.analog_cache_root) or None,
            restored_root=args.restored_root if praf is not None else None,
            warped_root=args.warped_root if praf is not None else None,
            neighbor_offsets=(-3, -2, -1, 1, 2, 3), prealigned=praf is not None, preload=False,
            sfp_meta_gop=args.sfp_meta_gop,
            scene_list=tuple(int(x) for x in args.scene_list.split(",") if x.strip()) or None,
        )
        scene_filter = tuple(int(x) for x in args.scenes.split(",") if x.strip())
        wanted = [
            index for index, (scene, _, _) in enumerate(dataset.records) if scene in scene_filter
        ]
        collected = {method: {"structure": [], "temporal": []} for method in methods}
        per_scene: dict[tuple[str, int], dict] = {}
        previous: dict[str, tuple[int, np.ndarray]] = {}
        for index in wanted:
            item = dataset[index]
            noisy = item["noisy"].float().unsqueeze(0).div_(255.0).to(device)
            clean = item["clean"].float().unsqueeze(0).div_(255.0).to(device)
            meta = item["meta"].float().unsqueeze(0).to(device)
            sfp_meta = item.get("sfp_meta", item["meta"]).float().unsqueeze(0).to(device)
            prior = item["prior"].float().unsqueeze(0).div_(255.0).to(device)
            neighbors = item["neighbors"].float().unsqueeze(0).div_(255.0).to(device)
            keys = item["keys"].float().unsqueeze(0).div_(255.0).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                sfp_out = sfp(noisy, meta=sfp_meta)["restored"].float().clamp(0, 1)
                praf_out = (praf(noisy, neighbors, keys, meta, prior=prior)["restored"].float().clamp(0, 1)
                            if praf is not None else None)
            predictions = {"raw": noisy, "sfp": sfp_out}
            if praf_out is not None:
                predictions["praf"] = praf_out
            gt_np = clean[0, 0].detach().cpu().numpy()
            frame = int(item["frame"])
            for method, prediction in predictions.items():
                pred_np = prediction[0, 0].detach().cpu().numpy()
                residual = pred_np - gt_np
                metrics_here = structure_metrics(residual, gt_np)
                collected[method]["structure"].append(metrics_here)
                bucket = per_scene.setdefault((method, int(item["sequence_id"])), {
                    "residual_lag1_horizontal": [], "residual_lag1_vertical": [],
                    "row_mean_error_sd_gray": [], "rmse_low_gray": [], "rmse_high_gray": [],
                    "temporal": []})
                for key in ("residual_lag1_horizontal", "residual_lag1_vertical",
                            "row_mean_error_sd_gray", "rmse_low_gray", "rmse_high_gray"):
                    bucket[key].append(metrics_here[key])
                last = previous.get(method)
                if last is not None and frame == last[0] + 1:
                    temporal = np.abs((pred_np - last[1]) - (gt_np - previous[f"{method}_gt"]))
                    collected[method]["temporal"].append(float(temporal.mean() * 255.0))
                    per_scene.setdefault((method, int(item["sequence_id"])), {
                        "residual_lag1_horizontal": [], "residual_lag1_vertical": [],
                        "row_mean_error_sd_gray": [], "rmse_low_gray": [],
                        "rmse_high_gray": [], "temporal": []})["temporal"].append(
                            float(temporal.mean() * 255.0))
                previous[method] = (frame, pred_np)
                previous[f"{method}_gt"] = gt_np

        entry = {"attenuation_db": condition(cid).attenuation_db, "frames": len(wanted),
                 "methods": {}}
        for method, data in collected.items():
            structure = data["structure"]
            entry["methods"][method] = {
                "residual_lag1_horizontal": float(np.nanmean([s["residual_lag1_horizontal"] for s in structure])),
                "residual_lag1_vertical": float(np.nanmean([s["residual_lag1_vertical"] for s in structure])),
                "row_mean_error_sd_gray": float(np.mean([s["row_mean_error_sd_gray"] for s in structure])),
                "rmse_low_gray": float(np.mean([s["rmse_low_gray"] for s in structure])),
                "rmse_high_gray": float(np.mean([s["rmse_high_gray"] for s in structure])),
                "temporal_difference_error_gray": float(np.mean(data["temporal"])) if data["temporal"] else None,
                "grey_bin_bias_gray": {
                    key: float(np.mean([s["grey_bin_bias_gray"].get(key, np.nan) for s in structure]))
                    for key in structure[0]["grey_bin_bias_gray"]
                },
            }
            rows.append({
                "condition_id": cid,
                "attenuation_db": entry["attenuation_db"],
                "method": method,
                **{key: value for key, value in entry["methods"][method].items()
                   if not isinstance(value, dict)},
                "grey_bin_bias_0_31": entry["methods"][method]["grey_bin_bias_gray"].get("0-31"),
                "grey_bin_bias_224_255": entry["methods"][method]["grey_bin_bias_gray"].get("224-255"),
            })
        for (method, scene_id), bucket in per_scene.items():
            scene_rows.append({
                "condition_id": cid, "method": method, "scene": f"{scene_id:03d}",
                "frames": len(bucket["rmse_high_gray"]) + len(bucket["temporal"]),
                **{key: float(np.mean(bucket[key])) for key in
                   ("residual_lag1_horizontal", "residual_lag1_vertical",
                    "row_mean_error_sd_gray", "rmse_low_gray", "rmse_high_gray")},
                "temporal_difference_error_gray": float(np.mean(bucket["temporal"]))
                if bucket["temporal"] else None,
            })
        result["conditions"][cid] = entry
        print(f"{cid}: " + "  ".join(
            f"{method}: rowSD={entry['methods'][method]['row_mean_error_sd_gray']:.2f} "
            f"HF={entry['methods'][method]['rmse_high_gray']:.2f}"
            for method in methods
        ), flush=True)

    result["seconds"] = round(time.perf_counter() - started, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.csv_out:
        with open(args.csv_out, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if args.scene_csv and scene_rows:
        with open(args.scene_csv, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(scene_rows[0]))
            writer.writeheader()
            writer.writerows(scene_rows)
    print(json.dumps({"out": args.out, "seconds": result["seconds"]}))


if __name__ == "__main__":
    main()



