r"""A1: swap only the reference-alignment source and re-run PRAF (fixed weights).

Plan: docs/PAPER_FIGURE_EXPERIMENT_PLAN.md, task A1, second half.

Pipeline: the same PRAF checkpoint (BurstK6 base64 / 52k EMA), the same targets,
prior, neighbour/key *sources* and metadata as the shipped cache; the only change
is which target image estimated the Farneback flow that produced the warped
reference tensors (A1 cache: raw / gt; 'none' = no warp at all).

Scopes:
    keys : only the two digital-Key slots are replaced
    all  : all eight reference slots are replaced

Outputs per run: JSON aggregate (per rate), optional per-frame dump, and a paired
comparison against the shipped SFP-flow baseline dump.

Example:
    python evaluate_a1_flow_swap.py --mode raw --scope all --gop 10 `
        --cache paper_out/20261210/A1/cache --baseline-samples <gop10 dump> `
        --out paper_out/20261210/A1/praf_raw_all.json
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

from analog_data import FRAMES, SPLITS, AnalogWindowDataset, analog_collate, key_indices
from analog_models import build_analog_model
from evaluate_analog import sobel_magnitude, summarize
from losses import ms_ssim_std_per_sample, ssim_per_sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("raw", "gt", "none", "sfp", "analog"))
    parser.add_argument("--scope", required=True, choices=("keys", "all"))
    parser.add_argument("--cache", default="paper_out/20261210/A1/cache")
    parser.add_argument("--cache-pattern", default=None,
                        help="cache filename pattern overriding the mode default, e.g. "
                             "a8_noise30_{rate}.npy; used by A8")
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--restored-root", default="data/analog_restored")
    parser.add_argument("--warped-root", default="data/analog_warped")
    parser.add_argument("--checkpoint", default="runs/analog_burstk6_base64_48k_ssim_v1/best_ema.pt")
    parser.add_argument("--base", type=int, default=64)
    parser.add_argument("--neighbors", default="-3,-2,-1,1,2,3")
    parser.add_argument("--gop", type=int, default=10)
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--baseline-samples", default=None)
    parser.add_argument("--samples-out", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rates = [int(part) for part in args.rates.split(",") if part.strip()]
    offsets = tuple(int(part) for part in args.neighbors.split(",") if part.strip())
    cache_dir = Path(args.cache)
    test_scenes = SPLITS["test"]
    local_of = {int(name): index for index, name in enumerate(test_scenes)}

    model = build_analog_model(
        "burstk", base=args.base, num_neighbors=len(offsets), num_keys=2
    ).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    baseline = None
    if args.baseline_samples:
        baseline = {}
        with Path(args.baseline_samples).open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                baseline[(record["scene"], int(record["frame"]), int(record["rate"]))] = record

    clean = np.load(Path(args.cache_root) / "clean.npy", mmap_mode="r")
    restored = {
        rate: np.load(Path(args.restored_root) / f"restored_{rate}.npy", mmap_mode="r")
        for rate in rates
    }
    aligned = {}
    if args.mode in ("raw", "gt", "analog"):
        for rate in rates:
            if args.cache_pattern:
                name = args.cache_pattern.format(rate=rate)
            elif args.mode == "analog":
                name = f"analog_{rate}.npy"
            else:
                name = f"aligned_{args.mode}_{rate}.npy"
            aligned[rate] = np.load(cache_dir / name, mmap_mode="r")

    result = {
        "condition": "analog",
        "task": "A1 flow-source swap",
        "mode": args.mode,
        "scope": args.scope,
        "gop": args.gop,
        "checkpoint": args.checkpoint,
        "arch": "burstk",
        "base": args.base,
        "rates": {},
    }
    samples_handle = Path(args.samples_out).open("w", encoding="utf-8") if args.samples_out else None
    pairs: list[dict] = []

    for rate in rates:
        dataset = AnalogWindowDataset(
            split="test", rates=[rate], gop=args.gop, crop_size=0, train=False,
            cache_root=args.cache_root, restored_root=args.restored_root,
            warped_root=args.warped_root, use_clean_keys=True,
            neighbor_offsets=offsets, prealigned=True, preload=False,
        )
        loader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
            pin_memory=True, collate_fn=analog_collate,
        )
        collected = {name: [] for name in ("psnr", "ssim", "ms_ssim_std", "input_psnr", "grad_corr", "hf_ratio")}
        locations = []
        with torch.no_grad():
            for batch in loader:
                noisy = batch["noisy"].to(device).float().div_(255.0)
                clean_t = batch["clean"].to(device).float().div_(255.0)
                meta = batch["meta"].to(device)
                prior = batch["prior"].to(device).float().div_(255.0)
                neighbors = batch["neighbors"]
                keys = batch["keys"]
                locals_ = [local_of[int(scene)] for scene in batch["scene"]]
                frames = [int(value) for value in batch["frame"]]

                if args.mode in ("raw", "gt", "analog"):
                    stacked = torch.stack(
                        [
                            torch.from_numpy(np.array(aligned[rate][local, frame]))
                            for local, frame in zip(locals_, frames)
                        ]
                    ).unsqueeze(2)  # [B, 8, 1, H, W]
                    stacked = stacked.to(device).float().div_(255.0)
                    if args.scope == "all":
                        neighbors = stacked[:, : len(offsets)]
                    keys = stacked[:, len(offsets):]
                elif args.mode == "none":
                    # unaligned sources: the Key pixels and the restored neighbour frames
                    if args.scope == "all":
                        neighbors = torch.stack(
                            [
                                torch.stack(
                                    [
                                        torch.from_numpy(
                                            np.array(
                                                restored[rate][
                                                    local, int(min(max(frame + offset, 0), FRAMES - 1))
                                                ]
                                            )
                                        )
                                        for offset in offsets
                                    ]
                                )
                                for local, frame in zip(locals_, frames)
                            ]
                        ).unsqueeze(2).to(device).float().div_(255.0)
                    keys = torch.stack(
                        [
                            torch.stack(
                                [
                                    torch.from_numpy(
                                        np.array(clean[local, key_indices(frame, args.gop)[index]])
                                    )
                                    for index in (0, 1)
                                ]
                            )
                            for local, frame in zip(locals_, frames)
                        ]
                    ).unsqueeze(2).to(device).float().div_(255.0)

                neighbors = neighbors.to(device).float().div_(255.0) if neighbors.dtype == torch.uint8 else neighbors
                if args.mode in ("raw", "gt", "analog", "none"):
                    keys = keys.to(device).float().div_(255.0) if keys.dtype == torch.uint8 else keys

                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    output = model(noisy, neighbors, keys, meta, prior=prior)
                restored_image = output["restored"].float().clamp(0.0, 1.0)
                error = restored_image - clean_t
                mse = error.pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
                input_mse = (noisy - clean_t).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
                grad_r = sobel_magnitude(restored_image)
                grad_c = sobel_magnitude(clean_t)
                grad_corr = (
                    (grad_r * grad_c).flatten(1).sum(dim=1)
                    / (grad_r.flatten(1).norm(dim=1) * grad_c.flatten(1).norm(dim=1)).clamp_min(1e-8)
                )
                high_r = (restored_image - torch.nn.functional.avg_pool2d(restored_image, 5, 1, 2)).flatten(1).std(dim=1)
                high_c = (clean_t - torch.nn.functional.avg_pool2d(clean_t, 5, 1, 2)).flatten(1).std(dim=1)
                collected["psnr"].extend((10.0 * torch.log10(1.0 / mse)).cpu().tolist())
                collected["ssim"].extend(ssim_per_sample(restored_image, clean_t).cpu().tolist())
                collected["ms_ssim_std"].extend(ms_ssim_std_per_sample(restored_image, clean_t).cpu().tolist())
                collected["input_psnr"].extend((10.0 * torch.log10(1.0 / input_mse)).cpu().tolist())
                collected["grad_corr"].extend(grad_corr.cpu().tolist())
                collected["hf_ratio"].extend((high_r / high_c.clamp_min(1e-6)).cpu().tolist())
                locations.extend(zip(batch["scene"], batch["frame"], [rate] * len(locals_)))

        per_frame = {name: np.asarray(values) for name, values in collected.items()}
        psnr_values, ssim_values = per_frame["psnr"], per_frame["ssim"]
        entry = {
            "count": int(psnr_values.size),
            "metrics": {
                name: summarize(values) for name, values in per_frame.items()
                if name not in ("input_psnr",)
            },
            "input_psnr": summarize(per_frame["input_psnr"]),
            "acceptance": {
                "tier_c_pass_rate": float(((psnr_values >= 25) & (ssim_values >= 0.90)).mean()),
                "worse_than_input_rate": float((psnr_values < per_frame["input_psnr"]).mean()),
            },
            "q25_psnr": float(np.percentile(psnr_values, 25)),
        }
        result["rates"][str(rate)] = entry
        for (scene, frame, rate_value), index in zip(locations, range(len(psnr_values))):
            if samples_handle is not None:
                samples_handle.write(json.dumps({
                    "scene": scene, "frame": int(frame), "rate": int(rate_value),
                    **{name: float(values[index]) for name, values in per_frame.items()},
                }, ensure_ascii=False) + "\n")
            if baseline is not None:
                reference = baseline.get((scene, int(frame), int(rate_value)))
                if reference is not None:
                    pairs.append(
                        {
                            "rate": int(rate_value),
                            "delta_psnr": float(psnr_values[index]) - float(reference["psnr"]),
                            "delta_ssim": float(ssim_values[index]) - float(reference["ssim"]),
                        }
                    )
        print(
            f"{rate} kSPS: n={entry['count']} psnr={entry['metrics']['psnr']['mean']:.3f} "
            f"ssim={entry['metrics']['ssim']['mean']:.4f} q25={entry['q25_psnr']:.3f}",
            flush=True,
        )

    if samples_handle is not None:
        samples_handle.close()

    if pairs:
        delta = np.array([pair["delta_psnr"] for pair in pairs])
        rng = np.random.default_rng(20261210)
        bootstrap = np.array([
            delta[rng.integers(0, delta.size, delta.size)].mean() for _ in range(5000)
        ])
        result["paired_vs_sfp"] = {
            "n": int(delta.size),
            "delta_psnr_mean": round(float(delta.mean()), 4),
            "ci95": [round(float(np.percentile(bootstrap, 2.5)), 4),
                     round(float(np.percentile(bootstrap, 97.5)), 4)],
            "win_rate": round(float((delta > 0).mean()), 4),
        }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
