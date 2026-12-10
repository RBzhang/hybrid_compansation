r"""A1-R: fixed-weight PRAF with the flow target as the only controlled variable.

Variants (all at L=10, 2,430 frames/rate, identical targets/prior/meta/weights):
    raw_independent      only the two independent digital-Key slots use raw-target flow
    raw_digital_derived  the Key slots *and* the neighbour slots that land on a Key
    raw_all              all eight slots use raw-target flow
    gt_all               all eight slots use GT-target flow (oracle, not deployable)

"normal" is the shipped SFP-flow cache and is not re-run: its per-frame dump from
the original test evaluation is the baseline (29.34 dB five-rate mean), which the
revision requires us to reproduce within 0.02 dB.

Outputs: praf_<variant>.json (+ optional samples) with per-rate metrics and a
scene-level paired bootstrap against the shipped baseline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from analog_data import SPLITS, AnalogWindowDataset, analog_collate, key_indices  # noqa: E402
from analog_models import build_analog_model  # noqa: E402
from losses import ssim_per_sample  # noqa: E402


def scene_bootstrap(deltas: dict[str, list[float]], seed: int = 20261210,
                    resamples: int = 5000) -> dict:
    scenes = sorted(deltas)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(resamples):
        picked = rng.choice(len(scenes), len(scenes), replace=True)
        means.append(float(np.concatenate([deltas[scenes[i]] for i in picked]).mean()))
    all_values = np.concatenate([deltas[scene] for scene in scenes])
    return {
        "delta_mean": round(float(all_values.mean()), 4),
        "ci95": [round(float(np.percentile(means, 2.5)), 4),
                 round(float(np.percentile(means, 97.5)), 4)],
        "win_rate": round(float((all_values > 0).mean()), 4),
        "frames": int(all_values.size), "scenes": len(scenes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True,
                        choices=("raw_independent", "raw_digital_derived", "raw_all", "gt_all"))
    parser.add_argument("--cache", default="rev_work/cache/a1r/cache")
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--restored-root", default="data/analog_restored")
    parser.add_argument("--warped-root", default="data/analog_warped")
    parser.add_argument("--checkpoint", default="runs/analog_burstk6_base64_48k_ssim_v1/best_ema.pt")
    parser.add_argument("--baseline", default="runs/analog_burstk6_base64_48k_ssim_v1/test_best_ema.samples.jsonl")
    parser.add_argument("--gop", type=int, default=10)
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--samples-out", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rates = [int(part) for part in args.rates.split(",") if part.strip()]
    offsets = (-3, -2, -1, 1, 2, 3)
    mode = "gt" if args.variant == "gt_all" else "raw"
    cache = Path(args.cache)
    scenes = [int(name) for name in SPLITS["test"]]
    local_of = {scene: index for index, scene in enumerate(scenes)}

    model = build_analog_model("burstk", base=64, num_neighbors=len(offsets), num_keys=2).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device,
                                     weights_only=False)["model"])
    model.eval()

    baseline = {}
    with Path(args.baseline).open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            baseline[(row["scene"], int(row["frame"]), int(row["rate"]))] = row

    result = {
        "variant": args.variant, "mode": mode, "gop": args.gop,
        "checkpoint": args.checkpoint, "arch": "burstk", "base": 64,
        "scope": {
            "raw_independent": "slots 6-7 only",
            "raw_digital_derived": "slots 6-7 plus neighbour slots that land on a Key",
            "raw_all": "all eight slots",
            "gt_all": "all eight slots, GT target flow (oracle)",
        }[args.variant],
        "rates": {},
    }
    samples_handle = Path(args.samples_out).open("w", encoding="utf-8") if args.samples_out else None
    pairs: list[dict] = []

    for rate in rates:
        arrays = np.load(cache / f"aligned_{mode}_{rate}.npy", mmap_mode="r")
        dataset = AnalogWindowDataset(
            split="test", rates=[rate], gop=args.gop, crop_size=0, train=False,
            cache_root=args.cache_root, restored_root=args.restored_root,
            warped_root=args.warped_root, use_clean_keys=True,
            neighbor_offsets=offsets, prealigned=True, preload=False,
        )
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True, collate_fn=analog_collate)
        collected = {"psnr": [], "ssim": []}
        locations = []
        with torch.no_grad():
            for batch in loader:
                noisy = batch["noisy"].to(device).float().div_(255.0)
                clean = batch["clean"].to(device).float().div_(255.0)
                meta = batch["meta"].to(device)
                prior = batch["prior"].to(device).float().div_(255.0)
                neighbors = batch["neighbors"].to(device).float().div_(255.0)
                keys = batch["keys"].to(device).float().div_(255.0)
                locals_ = [local_of[int(scene)] for scene in batch["scene"]]
                frames = [int(frame) for frame in batch["frame"]]

                stacked = torch.stack([
                    torch.from_numpy(np.array(arrays[local, frame]))
                    for local, frame in zip(locals_, frames)
                ]).to(device).float().div_(255.0)  # [B,8,1,H,W]

                if args.variant == "raw_all" or args.variant == "gt_all":
                    neighbors = stacked[:, :len(offsets)]
                    keys = stacked[:, len(offsets):]
                elif args.variant == "raw_independent":
                    keys = stacked[:, len(offsets):]
                elif args.variant == "raw_digital_derived":
                    keys = stacked[:, len(offsets):]
                    # replace only the neighbour slots that hit a Key under this GOP
                    for index, frame in enumerate(frames):
                        prev_key, next_key, _ = key_indices(frame, args.gop)
                        for slot, offset in enumerate(offsets):
                            position = int(min(max(frame + offset, 0), 99))
                            if position in (prev_key, next_key):
                                neighbors[index, slot] = stacked[index, slot]
                    # the raw cache slot for a Key-hit neighbour already holds the
                    # raw-flow warp of the same clean Key source.

                with torch.autocast(device_type=device.type, dtype=torch.float16,
                                    enabled=device.type == "cuda"):
                    output = model(noisy, neighbors, keys, meta, prior=prior)
                restored = output["restored"].float().clamp(0.0, 1.0)
                mse = (restored - clean).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
                collected["psnr"].extend((10.0 * torch.log10(1.0 / mse)).cpu().tolist())
                collected["ssim"].extend(ssim_per_sample(restored, clean).cpu().tolist())
                locations.extend(zip(batch["scene"], frames))

        psnr = np.asarray(collected["psnr"])
        ssim = np.asarray(collected["ssim"])
        entry = {
            "count": int(psnr.size),
            "psnr_mean": round(float(psnr.mean()), 4),
            "ssim_mean": round(float(ssim.mean()), 4),
            "Q25": round(float(((psnr >= 25) & (ssim >= 0.90)).mean()), 4),
            "Q30": round(float(((psnr >= 30) & (ssim >= 0.95)).mean()), 4),
        }
        result["rates"][str(rate)] = entry
        for (scene, frame), index in zip(locations, range(psnr.size)):
            reference = baseline.get((scene, frame, rate))
            if reference is not None:
                pairs.append({"scene": scene,
                              "delta": float(psnr[index]) - float(reference["psnr"])})
            if samples_handle is not None:
                samples_handle.write(json.dumps({
                    "scene": scene, "frame": frame, "rate": rate,
                    "psnr": float(psnr[index]), "ssim": float(ssim[index]),
                }) + "\n")
        print(f"{rate} kSPS: {entry}", flush=True)

    if samples_handle is not None:
        samples_handle.close()

    buckets: dict[str, list[float]] = {}
    for pair in pairs:
        buckets.setdefault(pair["scene"], []).append(pair["delta"])
    result["paired_vs_shipped_sfp"] = scene_bootstrap(buckets)
    result["five_rate_mean"] = round(float(np.mean(
        [result["rates"][str(rate)]["psnr_mean"] for rate in rates])), 4)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    print(f"{args.variant}: mean {result['five_rate_mean']} "
          f"delta {result['paired_vs_shipped_sfp']}")


if __name__ == "__main__":
    main()
