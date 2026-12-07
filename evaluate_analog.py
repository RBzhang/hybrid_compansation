r"""Full-frame evaluation on the measured analog dataset.

    conda run -n kun python evaluate_analog.py `
        --arch v3 --checkpoint runs\analog_v3_v1\best.pt `
        --cache-root data\analog_cache --restored-root data\analog_restored `
        --warped-root data\analog_warped --out runs\analog_v3_v1\test.json

Reports, per pixel rate: PSNR / RMSE / MAE / SSIM / standard MS-SSIM, Sobel
gradient correlation, high-frequency ratio, Tier A/B/C pass rates, the fraction
of frames worse than the input, and the PSNR broken down by distance to the
previous/next digital Key.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from analog_data import AnalogWindowDataset, analog_collate
from analog_models import build_analog_model
from losses import ms_ssim_std_per_sample, ssim_per_sample


def key_distance(frame: int, gop: int, length: int) -> tuple[int, int, int]:
    """Previous/next Key and ``next_valid`` for either dataset layout."""
    last_key = ((length - 1) // gop) * gop
    prev_key = (frame // gop) * gop
    next_key = min(((frame // gop) + 1) * gop, last_key)
    return prev_key, next_key, 1 if next_key > frame else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--arch", default=None, help="defaults to the checkpoint's training arch")
    parser.add_argument("--dataset", default="analog", choices=("analog", "xiph"),
                        help="analog = REDS-based capture; xiph = Xiph CIF/SIF capture")
    parser.add_argument("--fold", type=int, default=None,
                        help="xiph: use fold N of xiph_folds.json instead of the 18/7/7 split")
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--restored-root", default="data/analog_restored")
    parser.add_argument("--warped-root", default="data/analog_warped")
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--gop", type=int, default=5)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--neighbors", default="-1,1")
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--occlusion", action="store_true", help="feed occlusion masks to the gate")
    parser.add_argument("--key-variant", default="", help="Key cache suffix, e.g. flow")
    parser.add_argument("--ref-mode", default="normal", choices=("normal", "off", "keys-off", "neighbors-off", "self"),
                        help="ablation: replace references to test fallback / attribution")
    parser.add_argument("--samples-out", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def sobel_magnitude(image: torch.Tensor) -> torch.Tensor:
    kernel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=image.device, dtype=image.dtype
    ).view(1, 1, 3, 3)
    kernel_y = kernel_x.transpose(-1, -2)
    return torch.sqrt(
        F.conv2d(image, kernel_x, padding=1).pow(2) + F.conv2d(image, kernel_y, padding=1).pow(2) + 1e-12
    )


def summarize(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p5": float(np.percentile(values, 5)),
        "p95": float(np.percentile(values, 95)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    arch = args.arch or checkpoint.get("args", {}).get("arch", "nafnet")
    need_refs = arch in ("v3", "v3j", "burst", "burstk")
    use_keys = arch != "burst"
    offsets = tuple(int(part) for part in args.neighbors.split(",") if part.strip()) if need_refs else ()
    if arch in ("burst", "burstk"):
        model = build_analog_model(
            arch, base=args.base, num_neighbors=len(offsets),
            num_keys=2 if arch == "burstk" else 0,
        ).to(device)
    elif need_refs:
        model = build_analog_model(
            arch, base=args.base, num_neighbors=len(offsets), num_keys=2,
            use_occlusion=bool(args.occlusion),
            joint_flow=arch == "v3j",
        ).to(device)
    else:
        model = build_analog_model(arch, base=args.base).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    rates = [int(part) for part in args.rates.split(",") if part.strip()]
    result: dict[str, dict] = {
        "condition": "analog",
        "split": args.split,
        "checkpoint": args.checkpoint,
        "arch": arch,
        "gop": args.gop,
        "rates": {},
    }
    samples_handle = Path(args.samples_out).open("w", encoding="utf-8") if args.samples_out else None

    for rate in rates:
        if args.dataset == "xiph":
            from xiph_data import XiphWindowDataset, xiph_collate

            dataset = XiphWindowDataset(
                split=args.split,
                rates=[rate],
                gop=args.gop,
                crop_size=0,
                train=False,
                cache_root=args.cache_root,
                restored_root=args.restored_root if need_refs else None,
                warped_root=args.warped_root if need_refs else None,
                neighbor_offsets=offsets,
                preload=False,
                fold=args.fold,
            )
            collate = xiph_collate
        else:
            dataset = AnalogWindowDataset(
                split=args.split,
                rates=[rate],
                gop=args.gop,
                crop_size=0,
                train=False,
                cache_root=args.cache_root,
                restored_root=args.restored_root if need_refs else None,
                warped_root=args.warped_root if need_refs else None,
                use_clean_keys=use_keys,
                neighbor_offsets=offsets,
                prealigned=need_refs,
                use_masks=bool(args.occlusion),
                key_variant=args.key_variant,
                preload=False,
            )
            collate = analog_collate
        scene_lengths = (
            {scene["name"]: scene["length"] for scene in dataset.scenes}
            if args.dataset == "xiph" else None
        )
        loader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=0, pin_memory=True, collate_fn=collate,
        )
        collected = {name: [] for name in (
            "psnr", "rmse_255", "mae_255", "ssim", "ms_ssim_std", "grad_corr", "hf_ratio",
            "input_psnr", "input_ssim"
        )}
        locations: list[tuple] = []
        with torch.no_grad():
            for batch in loader:
                noisy = batch["noisy"].to(device).float().div_(255.0)
                clean = batch["clean"].to(device).float().div_(255.0)
                meta = batch["meta"].to(device)
                ref_masks = (
                    batch["ref_masks"].to(device) if batch.get("ref_masks") is not None else None
                )
                prior = (
                    batch["prior"].to(device).float().div_(255.0) if need_refs else None
                )
                neighbors = (
                    batch["neighbors"].to(device).float().div_(255.0) if need_refs else None
                )
                keys = (
                    batch["keys"].to(device).float().div_(255.0)
                    if need_refs and batch["keys"] is not None
                    else None
                )
                if args.ref_mode == "self":
                    oracle = clean.unsqueeze(1)
                    if neighbors is not None:
                        neighbors = oracle.expand(-1, neighbors.shape[1], -1, -1, -1)
                    if keys is not None:
                        keys = oracle.expand(-1, keys.shape[1], -1, -1, -1)
                if args.ref_mode in ("off", "keys-off") and keys is not None:
                    keys = noisy.unsqueeze(1).expand(-1, keys.shape[1], -1, -1, -1)
                if args.ref_mode in ("off", "neighbors-off") and neighbors is not None:
                    neighbors = noisy.unsqueeze(1).expand(-1, neighbors.shape[1], -1, -1, -1)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    output = model(noisy, neighbors, keys, meta, prior=prior, ref_masks=ref_masks)
                restored = output["restored"].float().clamp(0.0, 1.0)
                error = restored - clean
                mse = error.pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
                input_mse = (noisy - clean).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
                grad_r = sobel_magnitude(restored)
                grad_c = sobel_magnitude(clean)
                grad_corr = (
                    (grad_r * grad_c).flatten(1).sum(dim=1)
                    / (grad_r.flatten(1).norm(dim=1) * grad_c.flatten(1).norm(dim=1)).clamp_min(1e-8)
                )
                high_r = (restored - F.avg_pool2d(restored, 5, 1, 2)).flatten(1).std(dim=1)
                high_c = (clean - F.avg_pool2d(clean, 5, 1, 2)).flatten(1).std(dim=1)
                collected["psnr"].extend((10.0 * torch.log10(1.0 / mse)).cpu().tolist())
                collected["rmse_255"].extend((255.0 * torch.sqrt(mse)).cpu().tolist())
                collected["mae_255"].extend((255.0 * error.abs().flatten(1).mean(dim=1)).cpu().tolist())
                collected["ssim"].extend(ssim_per_sample(restored, clean).cpu().tolist())
                collected["ms_ssim_std"].extend(ms_ssim_std_per_sample(restored, clean).cpu().tolist())
                collected["grad_corr"].extend(grad_corr.cpu().tolist())
                collected["hf_ratio"].extend((high_r / high_c.clamp_min(1e-6)).cpu().tolist())
                collected["input_psnr"].extend((10.0 * torch.log10(1.0 / input_mse)).cpu().tolist())
                collected["input_ssim"].extend(ssim_per_sample(noisy, clean).cpu().tolist())
                locations.extend(zip(batch["scene"], batch["sequence_id"], batch["frame"], batch["rate"]))

        per_frame = {name: np.asarray(values) for name, values in collected.items()}
        psnr, ssim = per_frame["psnr"], per_frame["ssim"]
        entry = {
            "count": int(psnr.size),
            "metrics": {name: summarize(values) for name, values in per_frame.items()
                        if name not in ("input_psnr", "input_ssim")},
            "input_psnr": summarize(per_frame["input_psnr"]),
            "input_ssim": summarize(per_frame["input_ssim"]),
            "acceptance": {
                "tier_a_pass_rate": float(((psnr >= 35) & (ssim >= 0.98)).mean()),
                "tier_b_pass_rate": float(((psnr >= 30) & (ssim >= 0.95)).mean()),
                "tier_c_pass_rate": float(((psnr >= 25) & (ssim >= 0.90)).mean()),
                "worse_than_input_rate": float((psnr < per_frame["input_psnr"]).mean()),
            },
        }
        # PSNR by distance to the previous / next digital Key.
        buckets: dict[str, list[float]] = {}
        for (scene, sequence_id, frame, frame_rate), value in zip(locations, per_frame["psnr"]):
            length = scene_lengths[scene] if scene_lengths is not None else 100
            prev_key, next_key, next_valid = key_distance(int(frame), args.gop, length)
            buckets.setdefault(f"prev+{int(frame) - prev_key}", []).append(float(value))
            if next_valid:
                buckets.setdefault(f"next+{next_key - int(frame)}", []).append(float(value))
        entry["psnr_by_key_distance"] = {
            name: {"n": len(values), "mean": float(np.mean(values))} for name, values in sorted(buckets.items())
        }
        result["rates"][str(rate)] = entry
        if samples_handle is not None:
            for (scene, sequence_id, frame, frame_rate), index in zip(locations, range(len(psnr))):
                samples_handle.write(json.dumps({
                    "scene": scene,
                    "sequence_id": int(sequence_id),
                    "frame": int(frame),
                    "rate": int(frame_rate),
                    **{name: float(values[index]) for name, values in per_frame.items()},
                }, ensure_ascii=False) + "\n")
        print(f"{rate} kSPS: n={entry['count']} psnr={entry['metrics']['psnr']['mean']:.3f} "
              f"ssim={entry['metrics']['ssim']['mean']:.4f} "
              f"input={entry['input_psnr']['mean']:.3f} "
              f"tierC={entry['acceptance']['tier_c_pass_rate']:.1%} "
              f"tierB={entry['acceptance']['tier_b_pass_rate']:.1%}", flush=True)

    if samples_handle is not None:
        samples_handle.close()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()









