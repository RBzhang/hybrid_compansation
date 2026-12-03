r"""Compare the learned Key flow against the offline Farneback cache.

For every test No-Key frame and each GOP Key, computes the PSNR of the warped
clean Key against the clean target, both with:

  * Farneback (the already-built ``warped_keys_<rate>_gop<G>.npy`` cache), and
  * a learned ``FlowNet`` checkpoint (``train_analog_flow.py``).

    conda run -n kun python eval_analog_flow.py `
        --checkpoint runs\analog_flow_gop10_v1\best.pt --gop 10 `
        --cache-root data\analog_cache --restored-root data\analog_restored `
        --warped-root data\analog_warped --out runs\analog_flow_gop10_v1\key_alignment_test.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analog_data import FRAMES, SPLITS, key_indices
from flow_models import FlowNet, upsample_flow, warp_with_flow

RATES = (100, 200, 300, 400, 500)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--restored-root", default="data/analog_restored")
    parser.add_argument("--warped-root", default="data/analog_warped")
    parser.add_argument("--gop", type=int, default=10)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--scenes", type=int, default=0, help="0 = all split scenes")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def psnr(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = (prediction - target).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
    return 10.0 * torch.log10(1.0 / mse)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = FlowNet(base=checkpoint.get("args", {}).get("base", 24)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    print(f"loaded {args.checkpoint} (step {checkpoint.get('step')}, val {checkpoint.get('best_val_psnr')})")

    rates = [int(part) for part in args.rates.split(",") if part.strip()]
    scenes = SPLITS[args.split] if args.scenes <= 0 else SPLITS[args.split][: args.scenes]
    cache_root = Path(args.cache_root)
    clean = np.load(cache_root / "clean.npy", mmap_mode="r")
    result = {"checkpoint": args.checkpoint, "gop": args.gop, "split": args.split, "rates": {}}

    for rate in rates:
        restored = np.load(Path(args.restored_root) / f"restored_{rate}.npy", mmap_mode="r")
        farneback = np.load(Path(args.warped_root) / f"warped_keys_{rate}_gop{args.gop}.npy", mmap_mode="r")
        records = [(scene, frame) for scene in scenes for frame in range(FRAMES) if frame % args.gop != 0]
        stats = {"learned": [], "farneback": []}
        distances = {"learned": {}, "farneback": {}}
        with torch.no_grad():
            for start in range(0, len(records), args.batch_size):
                chunk = records[start : start + args.batch_size]
                targets = torch.stack([
                    torch.from_numpy(np.array(restored[int(scene), frame])) for scene, frame in chunk
                ]).float().div_(255.0).unsqueeze(1).to(device)
                gts = torch.stack([
                    torch.from_numpy(np.array(clean[int(scene), frame])) for scene, frame in chunk
                ]).float().div_(255.0).unsqueeze(1).to(device)
                key_indices_batch = [key_indices(frame, args.gop)[:2] for _, frame in chunk]
                for key_slot in (0, 1):
                    keys = torch.stack([
                        torch.from_numpy(np.array(clean[int(scene), key_indices_batch[index][key_slot]]))
                        for index, (scene, frame) in enumerate(chunk)
                    ]).float().div_(255.0).unsqueeze(1).to(device)
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                        flow = upsample_flow(model(targets, keys)["flow2"], gts.shape[-2:])
                        warped = warp_with_flow(keys, flow)
                    learned_psnr = psnr(warped.float(), gts)
                    fb = torch.stack([
                        torch.from_numpy(np.array(farneback[int(scene), frame, key_slot]))
                        for scene, frame in chunk
                    ]).float().div_(255.0).unsqueeze(1).to(device)
                    fb_psnr = psnr(fb, gts)
                    for index, (scene, frame) in enumerate(chunk):
                        distance = abs(frame - key_indices_batch[index][key_slot])
                        for name, value in (("learned", learned_psnr[index]), ("farneback", fb_psnr[index])):
                            stats[name].append(float(value))
                            distances[name].setdefault(distance, []).append(float(value))
        entry = {
            "n": len(stats["learned"]),
            "learned": float(np.mean(stats["learned"])),
            "farneback": float(np.mean(stats["farneback"])),
            "delta": float(np.mean(stats["learned"]) - np.mean(stats["farneback"])),
            "by_distance": {
                str(distance): {
                    "learned": float(np.mean(distances["learned"][distance])),
                    "farneback": float(np.mean(distances["farneback"][distance])),
                }
                for distance in sorted(distances["learned"])
            },
        }
        result["rates"][str(rate)] = entry
        print(f"{rate} kSPS n={entry['n']} learned={entry['learned']:.3f} farneback={entry['farneback']:.3f} "
              f"delta={entry['delta']:+.3f}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
