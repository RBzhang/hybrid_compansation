r"""A1-R: per-slot reference quality for the three flow-target variants.

Reads cache/aligned_{sfp,raw,gt}_{rate}.npy and computes PSNR / SSIM / valid
fraction of every aligned reference against the clean target, joined with the
source map (kind, source_frame, distance, duplicated).

GPU is used only for SSIM; PSNR is plain numpy.
Outputs: ref_quality.csv (one row per mode/rate/scene/frame/slot) + summary.json
with per rate x kind x distance aggregates.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from analog_data import FRAMES, SPLITS  # noqa: E402
from losses import ssim_per_sample  # noqa: E402

MODES = ("sfp", "raw", "gt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="rev_work/cache/a1r/cache")
    parser.add_argument("--source-map", default="rev_work/cache/a1r/source_map.csv")
    parser.add_argument("--clean-root", default="data/analog_cache")
    parser.add_argument("--split", default="test")
    parser.add_argument("--gop", type=int, default=10)
    parser.add_argument("--out", default="rev_work/results/A1R")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    scenes = [int(name) for name in SPLITS[args.split]]
    cache = Path(args.cache)
    clean = np.load(Path(args.clean_root) / "clean.npy", mmap_mode="r")

    sources = {}
    with Path(args.source_map).open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            sources[(int(row["rate"]), int(row["scene"]), int(row["frame"]), int(row["slot"]))] = row

    rates = (100, 200, 300, 400, 500)
    teacher_root = Path("rev_work/cache/teacher")
    rows = []
    for rate in rates:
        arrays = {mode: np.load(cache / f"aligned_{mode}_{rate}.npy", mmap_mode="r")
                  for mode in MODES}
        teacher = np.load(teacher_root / f"teacher_{rate}.npy", mmap_mode="r")
        for local, scene in enumerate(scenes):
            frames = [f for f in range(FRAMES) if f % args.gop != 0]
            for start in range(0, len(frames), 8):
                chunk = frames[start:start + 8]
                target = torch.stack([
                    torch.from_numpy(np.array(clean[scene, f])).unsqueeze(0).float().div_(255.0)
                    for f in chunk
                ]).to(device)  # [B,1,H,W]
                for mode in MODES:
                    batch = torch.stack([
                        torch.from_numpy(np.array(arrays[mode][local, f])).unsqueeze(1)
                        for f in chunk
                    ]).to(device)  # [B,8,1,H,W]
                    count = batch.shape[1]
                    flat = batch.reshape(-1, 1, batch.shape[-2], batch.shape[-1]).float().div_(255.0)
                    target_flat = target.unsqueeze(1).expand(-1, count, -1, -1, -1).reshape(
                        -1, 1, target.shape[-2], target.shape[-1])
                    mse = (flat - target_flat).pow(2).flatten(1).mean(dim=1).clamp_min(1e-12)
                    psnr = (10.0 * torch.log10(1.0 / mse)).cpu().numpy()
                    ssim = ssim_per_sample(flat, target_flat).cpu().numpy()
                    for offset, frame in enumerate(chunk):
                        for slot in range(count):
                            key = (rate, scene, frame, slot)
                            meta = sources.get(key, {})
                            rows.append({
                                "mode": mode, "rate": rate, "scene": scene, "frame": frame,
                                "slot": slot,
                                "kind": meta.get("kind", "?"),
                                "source_frame": int(meta.get("source_frame", -1)),
                                "distance": int(meta.get("distance", -1)),
                                "duplicated": int(meta.get("duplicated", 0)),
                                "psnr": round(float(psnr[offset * count + slot]), 4),
                                "ssim": round(float(ssim[offset * count + slot]), 5),
                                "valid_fraction": float(meta.get("valid_fraction", 1.0)),
                            })
        print(f"{rate} kSPS done", flush=True)

    header = list(rows[0])
    with (out / "ref_quality.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)

    # aggregates: per mode x rate x kind, and per mode x distance for digital Keys
    buckets = defaultdict(list)
    for row in rows:
        buckets[(row["mode"], row["rate"], row["kind"])].append(row["psnr"])
    key_distance = defaultdict(list)
    for row in rows:
        if row["kind"] == "digital" and row["duplicated"] == 0 and row["slot"] >= 6:
            key_distance[(row["mode"], row["distance"])].append(row["psnr"])
    summary = {
        "rows": len(rows),
        "aggregates": [
            {"mode": key[0], "rate": key[1], "kind": key[2], "n": len(values),
             "psnr_mean": round(float(np.mean(values)), 4)}
            for key, values in sorted(buckets.items())
        ],
        "digital_key_by_distance": {
            mode: {str(distance): round(float(np.mean(values)), 4)
                   for (m, distance), values in sorted(key_distance.items()) if m == mode}
            for mode in MODES
        },
        "note": "Distance aggregates exclude duplicated tail slots (duplicated=1) and use "
                "only the two independent digital Key slots; the source_map.csv keeps every slot.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(json.dumps(summary["digital_key_by_distance"], indent=2)[:600])


if __name__ == "__main__":
    main()
