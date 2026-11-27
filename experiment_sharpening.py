r"""Does the over-smoothed output benefit from a controlled high-frequency boost?

The fidelity report shows a high-frequency energy ratio of 0.67-0.85 (the model
outputs are smoother than the originals). This script sweeps an unsharp-mask
strength ``alpha`` on the model output,

    y = clamp(x + alpha * (x - gaussian5(x)), 0, 1)

and reports PSNR / SSIM / MS-SSIM / Tier-C pass rate. ``alpha = 0`` reproduces
the plain model output. A small positive ``alpha`` raising SSIM would mean the
structural metric can be improved by a free post-process; a monotone drop would
mean the residual blur is not a tunable sharpness issue.

Example
-------
    & $py .\experiment_sharpening.py `
        --data-root data/metaiot_received_dataset --condition=-70dB `
        --cache data/array_cache_severe `
        --checkpoint runs/warp_neg70_cleankey_v2_20k/best.pt `
        --out runs/fidelity_2026_11_25/sharpening_neg70.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as FF
from torch.utils.data import DataLoader

from data import MetaIoTFrameDataset, add_batch_key_diffs, collate_records
from losses import ms_ssim_std_per_sample, ssim_per_sample
from models import build_model

ALPHAS = (-0.2, -0.1, 0.0, 0.1, 0.2, 0.4, 0.6)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", default="warp")
    parser.add_argument("--metadata-dir", default=None)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def gaussian_blur(image: torch.Tensor) -> torch.Tensor:
    coords = torch.arange(5, device=image.device, dtype=image.dtype) - 2.0
    kernel_1d = torch.exp(-(coords * coords) / (2 * 1.5 * 1.5))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel = (kernel_1d[:, None] * kernel_1d[None, :]).view(1, 1, 5, 5)
    return FF.conv2d(FF.pad(image, (2, 2, 2, 2), mode="replicate"), kernel)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = MetaIoTFrameDataset(
        args.data_root,
        split=args.split,
        crop_size=0,
        train=False,
        conditions=[args.condition],
        compute_key_diffs=False,
        load_keys=True,
        cache_size=1024,
        array_cache_root=args.cache,
        key_source="clean",
        non_key_only=True,
        metadata_dir=args.metadata_dir,
        preload_arrays=True,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
                        pin_memory=True, collate_fn=collate_records)
    model = build_model(args.model, base=args.base).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    accumulators = {alpha: {"psnr": [], "ssim": [], "ms": []} for alpha in ALPHAS}
    with torch.no_grad():
        for batch in loader:
            noisy = batch["noisy"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)
            prev_key = batch["prev_key"].to(device, non_blocking=True)
            next_key = batch["next_key"].to(device, non_blocking=True)
            meta = batch["meta"].to(device, non_blocking=True)
            diff_batch = {"noisy": noisy, "prev_key": prev_key, "next_key": next_key, "meta": meta}
            add_batch_key_diffs(diff_batch)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(noisy, prev_key, next_key, diff_batch["meta"])
            restored = output["restored"].float().clamp(0.0, 1.0)
            detail = restored - gaussian_blur(restored)
            for alpha in ALPHAS:
                candidate = (restored + alpha * detail).clamp(0.0, 1.0)
                mse = (candidate - clean).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
                accumulators[alpha]["psnr"].extend((10.0 * torch.log10(1.0 / mse)).cpu().tolist())
                accumulators[alpha]["ssim"].extend(ssim_per_sample(candidate, clean).cpu().tolist())
                accumulators[alpha]["ms"].extend(ms_ssim_std_per_sample(candidate, clean).cpu().tolist())

    report = {"condition": args.condition, "checkpoint": args.checkpoint, "variants": []}
    for alpha in ALPHAS:
        values = accumulators[alpha]
        psnr = np.asarray(values["psnr"])
        ssim = np.asarray(values["ssim"])
        report["variants"].append(
            {
                "alpha": alpha,
                "psnr_mean": float(psnr.mean()),
                "ssim_mean": float(ssim.mean()),
                "ms_ssim_std_mean": float(np.mean(values["ms"])),
                "tier_c_pass_rate": float(((psnr >= 25) & (ssim >= 0.90)).mean()),
            }
        )
        print(
            f"alpha={alpha:+.1f}  PSNR={psnr.mean():.3f}  SSIM={ssim.mean():.4f}  "
            f"MS-SSIM={np.mean(values['ms']):.4f}  tierC={((psnr >= 25) & (ssim >= 0.90)).mean():.1%}",
            flush=True,
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
