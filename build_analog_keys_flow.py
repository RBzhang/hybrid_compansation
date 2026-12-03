r"""Rebuild the GOP Key cache with the learned flow (instead of Farneback).

Writes *separate* files so the Farneback caches stay reproducible:

    warped_keys_<rate>_gop<G>_flow.npy        [270,100,2,240,320]
    warped_keys_mask_<rate>_gop<G>_flow.npy   [270,100,2,60,80]

The mask is the forward-backward consistency of the learned flow,
``exp(-|f + warp(b, f)| / tau)``, at the gate resolution.

    conda run -n kun python build_analog_keys_flow.py `
        --checkpoint runs\analog_flow_gop10_v1\best.pt --gops 10,20 `
        --cache-root data\analog_cache --restored-root data\analog_restored `
        --out data\analog_warped
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from analog_data import FRAMES, HEIGHT, WIDTH, key_indices
from flow_models import FlowNet, upsample_flow, warp_with_flow

OUT_H, OUT_W = HEIGHT // 4, WIDTH // 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--restored-root", default="data/analog_restored")
    parser.add_argument("--out", default="data/analog_warped")
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--gops", default="10,20")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = FlowNet(base=checkpoint.get("args", {}).get("base", 24)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    rates = [int(part) for part in args.rates.split(",") if part.strip()]
    gops = [int(part) for part in args.gops.split(",") if part.strip()]
    cache_root = Path(args.cache_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clean = np.load(cache_root / "clean.npy", mmap_mode="r")
    scenes = clean.shape[0]
    started = time.perf_counter()

    for rate in rates:
        restored = np.load(Path(args.restored_root) / f"restored_{rate}.npy", mmap_mode="r")
        for gop in gops:
            keys_out = np.lib.format.open_memmap(
                out / f"warped_keys_{rate}_gop{gop}_flow.npy",
                mode="w+",
                dtype=np.uint8,
                shape=(scenes, FRAMES, 2, HEIGHT, WIDTH),
            )
            masks_out = np.lib.format.open_memmap(
                out / f"warped_keys_mask_{rate}_gop{gop}_flow.npy",
                mode="w+",
                dtype=np.uint8,
                shape=(scenes, FRAMES, 2, OUT_H, OUT_W),
            )
            frames_all = np.arange(FRAMES)
            for scene in range(scenes):
                for start in range(0, FRAMES, args.batch_size):
                    chunk = frames_all[start : start + args.batch_size]
                    target = torch.from_numpy(
                        np.ascontiguousarray(restored[scene, chunk])
                    ).float().div_(255.0).unsqueeze(1).to(device)
                    keys = []
                    for frame in chunk:
                        prev_key, next_key, _ = key_indices(int(frame), gop)
                        prev = np.asarray(clean[scene, prev_key])
                        nxt = np.asarray(clean[scene, next_key])
                        keys.append(np.stack([prev, nxt]))
                    keys = torch.from_numpy(np.stack(keys)).float().div_(255.0).unsqueeze(2).to(device)
                    with torch.no_grad(), torch.autocast(
                        device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
                    ):
                        for slot in (0, 1):
                            reference = keys[:, slot]
                            forward = upsample_flow(model(target, reference)["flow2"], (HEIGHT, WIDTH))
                            backward = upsample_flow(model(reference, target)["flow2"], (HEIGHT, WIDTH))
                            warped = warp_with_flow(reference, forward)
                            backward_warped = warp_with_flow(backward, forward)
                            consistency = (forward + backward_warped).float().pow(2).sum(dim=1).sqrt()
                            mask = torch.exp(-consistency / args.tau)
                            mask = torch.nn.functional.avg_pool2d(mask.unsqueeze(1), 4)
                            keys_out[scene, chunk, slot] = (
                                warped.float().clamp(0, 1).mul_(255).round().byte().cpu().numpy()[:, 0]
                            )
                            masks_out[scene, chunk, slot] = (
                                mask.clamp(0, 1).mul_(255).round().byte().cpu().numpy()[:, 0]
                            )
                if (scene + 1) % 60 == 0 or scene + 1 == scenes:
                    elapsed = time.perf_counter() - started
                    print(f"{rate} kSPS gop{gop}  {scene+1}/{scenes} scenes  {elapsed:.1f}s", flush=True)
            keys_out.flush()
            masks_out.flush()
            del keys_out, masks_out

    summary = {
        "checkpoint": str(args.checkpoint),
        "rates": rates,
        "gops": gops,
        "shape_keys": [scenes, FRAMES, 2, HEIGHT, WIDTH],
        "shape_mask": [scenes, FRAMES, 2, OUT_H, OUT_W],
        "tau": args.tau,
        "note": "learned flow from restored target to clean Key; mask from forward-backward consistency",
        "seconds": round(time.perf_counter() - started, 1),
    }
    (out / "keys_flow_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
