r"""Full-frame test evaluation for the multi-frame window prototype.

Mirrors the fidelity metrics used in ``evaluate_fidelity_report.py`` so the
prototype can be compared with the single-reference models on the same footing:
PSNR, RMSE/MAE in 8-bit levels, SSIM, standard MS-SSIM, gradient similarity,
high-frequency ratio and the frame-level acceptance tiers.

    & $py .\evaluate_window.py --data-root data/metaiot_received_dataset `
        --condition=-70dB --cache data/array_cache_severe `
        --checkpoint runs/window_neg70_v1/best.pt --out runs/window_neg70_v1/test.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from losses import ms_ssim_std_per_sample, ssim_per_sample
from warped_data import WarpedWindowDataset
from window_data import WindowDataset, shared_window_crop, window_collate
from window_models import build_window_model
from window_models_v2 import build_window_model_v2
from window_models_v3 import build_window_model_v3
from window_models_v3j import build_window_model_v3j


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--metadata-dir", default=None)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--crop-size", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--neighbors", default="-2,-1,1,2")
    parser.add_argument("--no-clean-keys", action="store_true")
    parser.add_argument("--arch", default="v1", choices=("v1", "v2", "v3", "v3j"))
    parser.add_argument("--neighbor-source", default="noisy", choices=("noisy", "restored"))
    parser.add_argument("--restored-cache", default=None)
    parser.add_argument("--warped-cache", default=None, help="pre-aligned reference cache (arch v3)")
    parser.add_argument("--samples-out", default=None)
    parser.add_argument("--ablate-meta", default="none",
                        choices=("none", "condition", "snr", "all"),
                        help="diagnostic: zero the condition id / SNR slots of meta")
    parser.add_argument("--film", action="store_true", help="checkpoint uses condition FiLM (arch v3)")
    parser.add_argument("--meta-condition-id", type=int, default=None,
                        help="diagnostic: override the condition id (0..7) in meta")
    parser.add_argument("--meta-snr", type=float, default=None,
                        help="diagnostic: override snr_db in meta (dB, clamped to +-70)")
    parser.add_argument("--online-align", action="store_true",
                        help="compute the reference warps at inference (no warped cache)")
    parser.add_argument("--out", required=True)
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
    offsets = [int(part) for part in args.neighbors.split(",") if part.strip()]
    if args.arch in ("v3", "v3j"):
        if not args.restored_cache:
            raise SystemExit(f"arch {args.arch} needs --restored-cache")
        if args.arch == "v3" and not args.warped_cache and not args.online_align:
            raise SystemExit("arch v3 needs --warped-cache (unless --online-align)")
        dataset = WarpedWindowDataset(
            data_root=args.data_root,
            split=args.split,
            condition=args.condition,
            cache=args.cache,
            warped_cache=args.warped_cache,
            restored_cache=args.restored_cache,
            metadata_dir=args.metadata_dir,
            neighbor_offsets=offsets,
            crop_size=args.crop_size,
            train=False,
            prealigned=args.arch == "v3" and not args.online_align,
        )
    else:
        dataset = WindowDataset(
            data_root=args.data_root,
            split=args.split,
            condition=args.condition,
            cache=args.cache,
            metadata_dir=args.metadata_dir,
            neighbor_offsets=offsets,
            use_clean_keys=not args.no_clean_keys,
            crop_size=args.crop_size,
            train=False,
            neighbor_source=args.neighbor_source,
            restored_cache=args.restored_cache,
        )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
                        pin_memory=True, collate_fn=window_collate)
    builders = {
        "v1": build_window_model,
        "v2": build_window_model_v2,
        "v3": build_window_model_v3,
        "v3j": build_window_model_v3j,
    }
    model = builders[args.arch](base=args.base, num_neighbors=len(offsets),
                                num_keys=0 if args.no_clean_keys else 2,
                                **({"use_film": args.film} if args.arch == "v3" else {})).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    collected = {name: [] for name in ("psnr", "rmse_255", "mae_255", "ssim", "ms_ssim_std",
                                       "grad_corr", "hf_ratio", "input_psnr")}
    locations: list[tuple[int, int]] = []
    with torch.no_grad():
        for batch in loader:
            batch = shared_window_crop(batch, args.crop_size, train=False)
            if args.online_align:
                from build_warped_reference_cache import aligned_warp

                target = batch["restored"].numpy()
                refs = batch["neighbors"].numpy()
                batch["neighbors"] = torch.from_numpy(np.stack([
                    [aligned_warp(target[i, 0], refs[i, j, 0], 1.0) for j in range(refs.shape[1])]
                    for i in range(refs.shape[0])
                ]))[:, :, None]
                if batch.get("keys") is not None:
                    key_refs = batch["keys"].numpy()
                    batch["keys"] = torch.from_numpy(np.stack([
                        [aligned_warp(target[i, 0], key_refs[i, j, 0], 1.0) for j in range(key_refs.shape[1])]
                        for i in range(key_refs.shape[0])
                    ]))[:, :, None]
            noisy = batch["noisy"].to(device)
            clean = batch["clean"].to(device)
            neighbors = batch["neighbors"].to(device).float().div_(255.0)
            keys = batch["keys"].to(device).float().div_(255.0) if batch["keys"] is not None else None
            meta = batch["meta"].to(device)
            if args.ablate_meta != "none" or args.meta_condition_id is not None or args.meta_snr is not None:
                meta = meta.clone()
            if args.ablate_meta != "none":
                if args.ablate_meta in ("condition", "all"):
                    meta[:, 6] = 0.0  # condition id
                if args.ablate_meta in ("snr", "all"):
                    meta[:, 4] = 0.0  # snr_db / 70
            if args.meta_condition_id is not None:
                meta[:, 6] = args.meta_condition_id / 7.0
            if args.meta_snr is not None:
                meta[:, 4] = max(min(args.meta_snr, 70.0), -70.0) / 70.0
            noisy = noisy.float().div_(255.0)
            clean = clean.float().div_(255.0)
            restored_prior = (
                batch["restored"].to(device).float().div_(255.0) if batch.get("restored") is not None else None
            )
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(noisy, neighbors, keys, meta, restored=restored_prior)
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
            locations.extend(zip(batch["sequence_id"], batch["frame"]))

    per_frame = {name: np.asarray(values) for name, values in collected.items()}
    psnr, ssim = per_frame["psnr"], per_frame["ssim"]
    result = {
        "condition": args.condition,
        "split": args.split,
        "checkpoint": args.checkpoint,
        "crop_size": args.crop_size,
        "num_neighbors": len(offsets),
        "use_clean_keys": not args.no_clean_keys,
        "count": int(psnr.size),
        "metrics": {name: summarize(values) for name, values in per_frame.items() if name != "input_psnr"},
        "input_psnr": summarize(per_frame["input_psnr"]),
        "acceptance": {
            "tier_a_pass_rate": float(((psnr >= 35) & (ssim >= 0.98)).mean()),
            "tier_b_pass_rate": float(((psnr >= 30) & (ssim >= 0.95)).mean()),
            "tier_c_pass_rate": float(((psnr >= 25) & (ssim >= 0.90)).mean()),
            "worse_than_input_rate": float((psnr < per_frame["input_psnr"]).mean()),
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.samples_out:
        with Path(args.samples_out).open("w", encoding="utf-8") as handle:
            for index, (sequence_id, frame) in enumerate(locations):
                handle.write(json.dumps({
                    "sequence_id": int(sequence_id),
                    "frame": int(frame),
                    "condition": args.condition,
                    **{name: float(values[index]) for name, values in per_frame.items()},
                }, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "metrics"}, indent=2, ensure_ascii=False))
    for name, values in result["metrics"].items():
        print(f"  {name:<12} mean={values['mean']:.4f} p5={values['p5']:.4f}")


if __name__ == "__main__":
    main()
