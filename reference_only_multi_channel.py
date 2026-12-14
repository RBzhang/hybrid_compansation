r"""Reference-only baselines (§5.2): hold-last and linear two-reference.

Both read **only** the clean GT references at this L's key positions -- never the
analogue observation, the prior, or any flow.  They answer the question "how much
of the Hybrid result comes from having sparse high-quality references at all".

Consequences that must be stated with the numbers:

* the reconstruction is **rate-independent** (the L references are the same GT
  frames for all five conditions), so the five conditions are not independent
  samples and are not averaged as if they were;
* these are low-cost baselines, not a state-of-the-art VFI bound, and they do not
  transmit the intermediate analogue frames, so "same reference density" is not
  "same total transmission budget".

Usage::

    python reference_only_multi_channel.py --split test --gop 10 `
        --out runs/attenuation_300ksps_20261213/metrics/reference_only_l10.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from losses import ssim_per_sample
from multi_channel_spec import FRAMES, HEIGHT, SPLITS, WIDTH, key_indices

SCENES_TEST = SPLITS["test"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--gop", type=int, default=10)
    parser.add_argument("--cache-root", default="data/multi_channel_cache")
    parser.add_argument("--out", required=True)
    parser.add_argument("--samples-out", default=None,
                        help="optional per-frame CSV (scene, frame, gop, method, psnr, ssim, mse)")
    parser.add_argument("--scene-out", default=None,
                        help="optional per-scene mean CSV")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def metrics(prediction: np.ndarray, target: np.ndarray, device) -> tuple[float, float, float, float]:
    pred = torch.from_numpy(prediction.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)
    tgt = torch.from_numpy(target.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)
    mse = float((pred - tgt).pow(2).mean())
    psnr = 10.0 * np.log10(1.0 / max(mse, 1e-12))
    ssim = float(ssim_per_sample(pred, tgt))
    mae = float(255.0 * (pred - tgt).abs().mean())
    return psnr, ssim, mse, mae


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    started = time.perf_counter()
    clean = np.load(Path(args.cache_root) / "clean.npy", mmap_mode="r")
    scenes = [int(name) for name in SPLITS[args.split]]
    methods = ("hold_last", "linear_two_reference")
    collected = {method: {"psnr": [], "ssim": [], "mse": [], "mae": []} for method in methods}
    per_frame: list[dict] = []
    keys_per_scene = len(range(0, FRAMES, args.gop))
    for scene in scenes:
        for frame in range(FRAMES):
            if frame % args.gop == 0:
                continue
            prev_key, next_key, next_valid = key_indices(frame, args.gop)
            target = np.asarray(clean[scene, frame])
            previous = np.asarray(clean[scene, prev_key], dtype=np.float32)
            predictions = {"hold_last": previous}
            if next_valid:
                following = np.asarray(clean[scene, next_key], dtype=np.float32)
                alpha = (frame - prev_key) / float(next_key - prev_key)
                predictions["linear_two_reference"] = (1.0 - alpha) * previous + alpha * following
            else:
                # no future Key: the causal fallback repeats the previous Key
                predictions["linear_two_reference"] = previous
            for method, prediction in predictions.items():
                prediction = np.clip(prediction, 0.0, 255.0).round().astype(np.uint8)
                psnr, ssim, mse, mae = metrics(prediction, target, device)
                per_frame.append({"scene": f"{scene:03d}", "frame": frame, "gop": args.gop,
                                  "method": method, "psnr": psnr, "ssim": ssim,
                                  "mse": mse, "mae": mae})
                collected[method]["psnr"].append(psnr)
                collected[method]["ssim"].append(ssim)
                collected[method]["mse"].append(mse)
                collected[method]["mae"].append(mae)
        if (scene + 1) % 5 == 0:
            print(f"  {scene + 1}/{len(scenes)} scenes ({time.perf_counter() - started:.0f}s)",
                  flush=True)

    result = {
        "kind": "reference_only_baselines",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "split": args.split,
        "gop": args.gop,
        "scenes": len(scenes),
        "frames_per_scene": FRAMES - keys_per_scene,
        "targets": len(scenes) * (FRAMES - keys_per_scene),
        "rate_dependence": "none: only GT references are read, so the five attenuation "
                           "conditions share the same predictions and are not independent samples",
        "caveats": [
            "low-cost baselines, not a state-of-the-art VFI bound",
            "they transmit no analogue intermediate frame, so the same reference density is "
            "not the same total transmission budget",
            "tail frames have no future Key; the linear variant falls back to hold-last",
        ],
        "methods": {},
    }
    for method in methods:
        data = {key: np.asarray(values) for key, values in collected[method].items()}
        psnr, ssim = data["psnr"], data["ssim"]
        result["methods"][method] = {
            "frames": int(psnr.size),
            "psnr_mean": float(psnr.mean()),
            "ssim_mean": float(ssim.mean()),
            "mse_mean": float(data["mse"].mean()),
            "mae_255_mean": float(data["mae"].mean()),
            "pooled_psnr": float(10.0 * np.log10(1.0 / max(data["mse"].mean(), 1e-12))),
            "q25_rate": float(((psnr >= 25) & (ssim >= 0.90)).mean()),
            "q30_rate": float(((psnr >= 30) & (ssim >= 0.95)).mean()),
            "psnr_p5": float(np.percentile(psnr, 5)),
            "psnr_p95": float(np.percentile(psnr, 95)),
        }
    result["seconds"] = round(time.perf_counter() - started, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if args.samples_out:
        import csv
        import gzip
        with gzip.open(args.samples_out, "wt", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(per_frame[0].keys()))
            writer.writeheader()
            writer.writerows(per_frame)
    if args.scene_out:
        import csv
        with open(args.scene_out, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["gop", "scene", "method", "frames", "psnr_mean", "ssim_mean", "mse_mean"])
            writer.writeheader()
            for method in methods:
                for scene in sorted({row["scene"] for row in per_frame}):
                    rows = [row for row in per_frame if row["method"] == method and row["scene"] == scene]
                    writer.writerow({"gop": args.gop, "scene": scene, "method": method,
                                     "frames": len(rows),
                                     "psnr_mean": sum(row["psnr"] for row in rows) / len(rows),
                                     "ssim_mean": sum(row["ssim"] for row in rows) / len(rows),
                                     "mse_mean": sum(row["mse"] for row in rows) / len(rows)})
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({method: {key: round(value, 4) for key, value in values.items()
                               if isinstance(value, float)}
                      for method, values in result["methods"].items()}, indent=2))


if __name__ == "__main__":
    main()
