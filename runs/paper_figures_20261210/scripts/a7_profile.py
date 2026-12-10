r"""A7: model complexity, latency and memory for the SFP + PRAF pipeline.

Plan: docs/PAPER_FIGURE_EXPERIMENT_PLAN.md, task A7.

Measured on the same device, 320x240, batch 1, fp16 autocast, after warm-up and
synchronisation: SFP forward, PRAF fusion forward, and the offline Farneback flow
that the shipped system precomputes (CPU, half-scale 21x21 three-level search).
The end-to-end number is reported for both the shipped offline-cache pipeline and
a hypothetical online pipeline; it is *not* a radio delivery latency.

Outputs: profile.json, figures/complexity.{png,pdf}
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from analog_key_augment import noise  # noqa: F401  (import kept for parity of env)
from analog_models import build_analog_model, count_parameters
from build_a1_alignment import farneback

HEIGHT, WIDTH = 240, 320
OFFSETS = (-3, -2, -1, 1, 2, 3)


def time_forward(model, inputs: dict, device, warmup: int = 5, iters: int = 30) -> dict:
    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
    for _ in range(warmup):
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                             enabled=device.type == "cuda"):
            model(**inputs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    times = []
    for _ in range(iters):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                             enabled=device.type == "cuda"):
            model(**inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append((time.perf_counter() - started) * 1000.0)
    peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    return {
        "p50_ms": round(float(np.percentile(times, 50)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "mean_ms": round(float(statistics.fmean(times)), 2),
        "peak_vram_gib": round(float(peak), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="paper_out/20261210/A7")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--flow-frames", type=int, default=20)
    args = parser.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    sfp = build_analog_model("nafnet", base=32).to(device).eval()
    praf = build_analog_model("burstk", base=64, num_neighbors=len(OFFSETS), num_keys=2).to(device).eval()

    noisy = torch.rand(1, 1, HEIGHT, WIDTH, device=device)
    prior = torch.rand(1, 1, HEIGHT, WIDTH, device=device)
    neighbors = torch.rand(1, len(OFFSETS), 1, HEIGHT, WIDTH, device=device)
    keys = torch.rand(1, 2, 1, HEIGHT, WIDTH, device=device)
    meta = torch.zeros(1, 12, device=device)
    meta[:, 4] = 0.4

    sfp_time = time_forward(
        sfp, {"noisy": noisy, "neighbors": None, "keys": None, "meta": None}, device
    )
    praf_time = time_forward(
        praf, {"noisy": noisy, "neighbors": neighbors, "keys": keys, "meta": meta, "prior": prior},
        device,
    )

    # offline Farneback flow cost (CPU, half scale) on synthetic 320x240 frames
    source = np.random.default_rng(0).random((HEIGHT, WIDTH)).astype(np.float32)
    reference = np.random.default_rng(1).random((HEIGHT, WIDTH)).astype(np.float32)
    farneback(source, reference, 0.5)  # warm-up
    flow_times = []
    for _ in range(args.flow_frames):
        started = time.perf_counter()
        farneback(source, reference, 0.5)
        flow_times.append((time.perf_counter() - started) * 1000.0)
    flow = {
        "p50_ms": round(float(np.percentile(flow_times, 50)), 2),
        "p95_ms": round(float(np.percentile(flow_times, 95)), 2),
        "per_frame": "one target -> one reference; PRAF needs 8 (6 neighbours + 2 Keys)",
    }

    profile = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "resolution": [HEIGHT, WIDTH],
        "batch": 1,
        "precision": "fp16 autocast",
        "parameters": {
            "sfp_nafnet_base32": int(count_parameters(sfp)),
            "praf_burstk_base64": int(count_parameters(praf)),
        },
        "latency": {"sfp_forward": sfp_time, "praf_forward": praf_time, "farneback_cpu": flow},
        "end_to_end_ms": {
            "offline_cache_pipeline": round(sfp_time["p50_ms"] + praf_time["p50_ms"] * 1.0, 2),
            "online_pipeline": round(
                sfp_time["p50_ms"] + 8 * flow["p50_ms"] + praf_time["p50_ms"], 2
            ),
            "note": "offline = SFP + fusion (flow and warps precomputed and cached); "
                    "online = SFP + 8 flows + fusion; neither is a radio delivery latency.",
        },
        "ensemble": "the two-seed ensemble is four PRAF forward passes, not a wider network",
    }
    (out / "profile.json").write_text(json.dumps(profile, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    labels = ["SFP\nforward", "PRAF\nforward", "Farneback\n(1 ref)"]
    values = [sfp_time["p50_ms"], praf_time["p50_ms"], flow["p50_ms"]]
    errors = [
        [sfp_time["p50_ms"] - sfp_time["p50_ms"], praf_time["p50_ms"] - praf_time["p50_ms"],
         flow["p50_ms"] - flow["p50_ms"]],
        [sfp_time["p95_ms"] - sfp_time["p50_ms"], praf_time["p95_ms"] - praf_time["p50_ms"],
         flow["p95_ms"] - flow["p50_ms"]],
    ]
    ax.bar(labels, values, color=["#4C72B0", "#C44E52", "#55A868"], width=0.55)
    ax.errorbar(labels, values, yerr=errors, fmt="none", ecolor="black", capsize=4, linewidth=1)
    ax.set_ylabel("latency, batch 1, 320x240 (ms)")
    ax.set_title("Pipeline cost (p50 with p95 whiskers)", fontsize=10)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out / "figures" / f"complexity.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(profile["latency"], indent=2))


if __name__ == "__main__":
    main()
