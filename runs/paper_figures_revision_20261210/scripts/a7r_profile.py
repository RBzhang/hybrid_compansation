r"""A7-R: real-weight, real-frame profiling of the SFP + PRAF pipeline.

The round-1 numbers were module micro-benchmarks on random tensors.  This script
loads the actual shipped weights, takes real 320x240 test frames at three
representative rates (100/300/500 kSPS), and measures with batch=1, FP16, fixed
device and CPU thread count, after 20 warm-up iterations:

    sfp_forward        noisy -> SFP
    cache_read_h2d     8 reference tensors + prior + noisy from the uint8 caches to GPU
    farneback_8        8 Farneback flow estimates + warps on CPU (online mode)
    praf_forward       fusion with cached references
    pipeline_offline   cache read + SFP + fusion (the shipped design)
    pipeline_online    cache read of the observation only + SFP + 8 flows + fusion

The numbers are compute latencies, not radio delivery latency.  Non-causal future
frames are already in the offline cache and are not waited for.

Outputs: profile.json (p50/p95 per component and rate), figures/a7r_latency.{png,pdf}
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from analog_data import AnalogWindowDataset, analog_collate, key_indices  # noqa: E402
from analog_models import build_analog_model, count_parameters  # noqa: E402

RATES = (100, 300, 500)
SCENES = (243, 244)
FRAMES_PER_RATE = 100


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def stats(values: list[float]) -> dict:
    return {"p50_ms": round(float(np.percentile(values, 50)), 2),
            "p95_ms": round(float(np.percentile(values, 95)), 2),
            "mean_ms": round(float(statistics.fmean(values)), 2)}


def farneback(source: np.ndarray, reference: np.ndarray, scale: float = 0.5) -> np.ndarray:
    small_s = cv2.resize(source, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small_r = cv2.resize(reference, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    flow = cv2.calcOpticalFlowFarneback(small_s, small_r, None, 0.5, 3, 21, 5, 7, 1.5, 0)
    flow = cv2.resize(flow, (source.shape[1], source.shape[0]), interpolation=cv2.INTER_LINEAR)
    return flow / scale


def warp(image: np.ndarray, flow: np.ndarray) -> np.ndarray:
    height, width = image.shape
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32),
                                 np.arange(height, dtype=np.float32))
    return cv2.remap(image, grid_x + flow[..., 0], grid_y + flow[..., 1],
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sfp", default="runs/analog_nafnet_24k_fft_v1/best.pt")
    parser.add_argument("--praf", default="runs/analog_burstk6_base64_48k_ssim_v1/best_ema.pt")
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--restored-root", default="data/analog_restored")
    parser.add_argument("--warped-root", default="data/analog_warped")
    parser.add_argument("--out", default="rev_work/results/A7R")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)

    sfp = build_analog_model("nafnet", base=32).to(device).eval()
    sfp.load_state_dict(torch.load(args.sfp, map_location=device, weights_only=False)["model"])
    praf = build_analog_model("burstk", base=64, num_neighbors=6, num_keys=2).to(device).eval()
    praf.load_state_dict(torch.load(args.praf, map_location=device, weights_only=False)["model"])

    result = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "precision": "fp16 autocast", "batch": 1, "resolution": [240, 320],
        "torch_threads": torch.get_num_threads(),
        "parameters": {"sfp": int(count_parameters(sfp)), "praf": int(count_parameters(praf))},
        "warmup": args.warmup, "iterations": args.iterations,
        "scenes": list(SCENES), "frames_per_rate": FRAMES_PER_RATE,
        "rates": {},
        "note": "offline = cached references; online = 8 flows computed per frame. "
                "Neither is a radio delivery latency.",
    }
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for rate in RATES:
        dataset = AnalogWindowDataset(
            split="test", rates=[rate], gop=5, crop_size=0, train=False,
            cache_root=args.cache_root, restored_root=args.restored_root,
            warped_root=args.warped_root, neighbor_offsets=(-3, -2, -1, 1, 2, 3),
            prealigned=True, preload=False,
        )
        wanted = {(str(scene), frame) for scene in SCENES for frame in range(FRAMES_PER_RATE)}
        indices = []
        for position, record in enumerate(dataset.records):
            if (record[0], record[2]) in wanted:
                indices.append(position)
        indices = indices[:FRAMES_PER_RATE]
        if len(indices) < FRAMES_PER_RATE:
            print(f"warning: only {len(indices)} frames available at {rate} kSPS")
        if not indices:
            result["rates"][str(rate)] = {"samples": 0, "skipped": "no matching frames"}
            continue

        batches = [analog_collate([dataset[index]]) for index in indices]
        # warm-up
        for batch in batches[: args.warmup]:
            noisy = batch["noisy"].to(device).float().div_(255.0)
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                                 enabled=device.type == "cuda"):
                sfp(noisy)
        sync(device)

        sfp_times, cache_times, fusion_times, offline_times, online_times, flow_times = (
            [], [], [], [], [], [])
        for batch in batches:
            # cache read + H2D of everything the fusion model needs
            t0 = time.perf_counter()
            noisy_cpu = batch["noisy"].float().div_(255.0)
            prior_cpu = batch["prior"].float().div_(255.0)
            neighbors_cpu = batch["neighbors"].float().div_(255.0)
            keys_cpu = batch["keys"].float().div_(255.0)
            meta_cpu = batch["meta"]
            noisy = noisy_cpu.to(device)
            prior = prior_cpu.to(device)
            neighbors = neighbors_cpu.to(device)
            keys = keys_cpu.to(device)
            meta = meta_cpu.to(device)
            sync(device)
            cache_times.append((time.perf_counter() - t0) * 1000)

            # SFP forward
            t0 = time.perf_counter()
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                                 enabled=device.type == "cuda"):
                restored = sfp(noisy)["restored"]
            sync(device)
            sfp_times.append((time.perf_counter() - t0) * 1000)

            # fusion with cached references
            t0 = time.perf_counter()
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                                 enabled=device.type == "cuda"):
                praf(noisy, neighbors, keys, meta, prior=prior)
            sync(device)
            fusion_times.append((time.perf_counter() - t0) * 1000)

            # complete offline pipeline (cache read -> SFP -> fusion), wall clock
            t0 = time.perf_counter()
            _ = batch["noisy"].float().div_(255.0).to(device)
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                                 enabled=device.type == "cuda"):
                sfp_out = sfp(noisy)["restored"]
                praf(noisy, neighbors, keys, meta, prior=sfp_out)
            sync(device)
            offline_times.append((time.perf_counter() - t0) * 1000)

            # online: 8 flows on CPU plus warps, then fusion
            t0 = time.perf_counter()
            target = batch["prior"][0, 0].numpy().astype(np.float32)
            refs = []
            for slot in range(batch["neighbors"].shape[1]):
                source = batch["neighbors"][0, slot, 0].numpy().astype(np.float32)
                refs.append(warp(source, farneback(target, source)))
            online_flow = (time.perf_counter() - t0) * 1000
            flow_times.append(online_flow)
            t0 = time.perf_counter()
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                                 enabled=device.type == "cuda"):
                sfp_out = sfp(noisy)["restored"]
                praf(noisy, neighbors, keys, meta, prior=sfp_out)
            sync(device)
            online_times.append(online_flow + (time.perf_counter() - t0) * 1000)

        result["rates"][str(rate)] = {
            "samples": len(batches),
            "cache_read_h2d": stats(cache_times),
            "sfp_forward": stats(sfp_times),
            "farneback_8_plus_warp_cpu": stats(flow_times),
            "praf_forward_cached_refs": stats(fusion_times),
            "pipeline_offline": stats(offline_times),
            "pipeline_online": stats(online_times),
        }
        print(f"{rate} kSPS: {json.dumps(result['rates'][str(rate)])[:220]}", flush=True)

    if device.type == "cuda":
        result["peak_vram_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
    (out / "profile.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    labels = ["cache+H2D", "SFP", "Farneback x8", "fusion", "offline total", "online total"]
    keys_map = ["cache_read_h2d", "sfp_forward", "farneback_8_plus_warp_cpu",
                "praf_forward_cached_refs", "pipeline_offline", "pipeline_online"]
    width = 0.8 / len(RATES)
    positions = np.arange(len(labels))
    for index, rate in enumerate(RATES):
        values = [result["rates"][str(rate)][key]["p50_ms"] for key in keys_map]
        ax.bar(positions + index * width, values, width, label=f"{rate} kSPS")
    ax.set_xticks(positions + 0.4 - width / 2, labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("latency, batch 1, 320x240, fp16 (ms, p50)")
    ax.set_title("A7-R: real-weight component and pipeline latency", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out / "figures" / f"a7r_latency.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({k: result[k] for k in ("parameters", "peak_vram_gib")}, indent=2))


if __name__ == "__main__":
    main()
