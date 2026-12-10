r"""A6-R / A8-R: fixed-weight PRAF on L=5 with one controlled reference change.

Variants:
    a6_independent        only the two independent digital-Key slots become GT-free
    a6_all_digital        the Key slots *and* the neighbour slots that land on a Key
    a6_all_analog_raw     all eight slots GT-free, raw-target flow (old-A6 comparison)
    a8_<cond>_<flow>      digital-Key sources degraded with source-consistent seeds;
                          <flow> = clean_flow (diagnostic) or deg_flow (deployable)

Baseline: the A2 L=5 dump of the same shipped model (30.653 dB five-rate mean).
Deltas are always variant - normal, as the revision requires.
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
    parser.add_argument("--task", required=True, choices=("a6", "a8"))
    parser.add_argument("--variant", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--restored-root", default="data/analog_restored")
    parser.add_argument("--warped-root", default="data/analog_warped")
    parser.add_argument("--checkpoint", default="runs/analog_burstk6_base64_48k_ssim_v1/best_ema.pt")
    parser.add_argument("--baseline", default="runs/paper_figures_20261210/A2/dumps/praf_l5.samples.jsonl")
    parser.add_argument("--gop", type=int, default=5)
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--samples-out", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rates = [int(part) for part in args.rates.split(",") if part.strip()]
    offsets = (-3, -2, -1, 1, 2, 3)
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

    cache = Path(args.cache)
    arrays = {}
    for rate in rates:
        if args.task == "a6":
            mode = "raw" if args.variant == "a6_all_analog_raw" else "sfp"
            arrays[rate] = np.load(cache / f"{mode}_{rate}.npy", mmap_mode="r")
        else:
            # cache files are named {condition}_{flow}_{rate}.npy; variant is a8_<...>
            stem = args.variant[3:] if args.variant.startswith("a8_") else args.variant
            arrays[rate] = np.load(cache / f"{stem}_{rate}.npy", mmap_mode="r")

    result = {
        "task": args.task, "variant": args.variant, "gop": args.gop,
        "checkpoint": args.checkpoint, "rates": {}, "modified_slots": 0,
    }
    samples_handle = Path(args.samples_out).open("w", encoding="utf-8") if args.samples_out else None
    pairs: list[dict] = []
    modified = 0
    total_slots = 0

    for rate in rates:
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
                    torch.from_numpy(np.array(arrays[rate][local, frame]))
                    for local, frame in zip(locals_, frames)
                ]).to(device).float().div_(255.0)  # [B, 8 or 2, 1, H, W]

                if args.task == "a6":
                    key_slots = stacked[:, len(offsets):]
                    keys = key_slots
                    modified += key_slots.shape[0] * 2
                    total_slots += key_slots.shape[0] * 2
                    if args.variant == "a6_all_digital":
                        for index, frame in enumerate(frames):
                            prev_key, next_key, _ = key_indices(frame, args.gop)
                            for slot, offset in enumerate(offsets):
                                position = int(min(max(frame + offset, 0), 99))
                                if position in (prev_key, next_key):
                                    neighbors[index, slot] = stacked[index, slot]
                                    modified += 1
                                    total_slots += 1
                    elif args.variant == "a6_all_analog_raw":
                        neighbors = stacked[:, :len(offsets)]
                        modified += stacked.shape[0] * len(offsets)
                        total_slots += stacked.shape[0] * len(offsets)
                else:
                    keys = stacked
                    modified += stacked.shape[0] * 2
                    total_slots += stacked.shape[0] * 2
                    for index, frame in enumerate(frames):
                        prev_key, next_key, _ = key_indices(frame, args.gop)
                        for slot, offset in enumerate(offsets):
                            position = int(min(max(frame + offset, 0), 99))
                            if position == prev_key:
                                neighbors[index, slot] = stacked[index, 0]
                                modified += 1
                            elif position == next_key:
                                neighbors[index, slot] = stacked[index, 1]
                                modified += 1
                        total_slots += len(offsets)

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
    result["paired_vs_normal"] = scene_bootstrap(buckets)
    result["five_rate_mean"] = round(float(np.mean(
        [result["rates"][str(rate)]["psnr_mean"] for rate in rates])), 4)
    result["five_rate_Q25"] = round(float(np.mean(
        [result["rates"][str(rate)]["Q25"] for rate in rates])), 4)
    result["modified_slots"] = modified
    result["total_slots"] = total_slots
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    print(f"{args.variant}: mean {result['five_rate_mean']} "
          f"delta {result['paired_vs_normal']['delta_mean']} "
          f"slots {modified}/{total_slots}")


if __name__ == "__main__":
    main()
