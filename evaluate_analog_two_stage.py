r"""Evaluate the two-stage (burst + Key-gated refiner) model on the analog test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from analog_data import AnalogWindowDataset, analog_collate
from analog_models import build_analog_model
from evaluate_analog import sobel_magnitude, summarize
from losses import ms_ssim_std_per_sample, ssim_per_sample
from train_analog_two_stage import TwoStageModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-checkpoint", required=True)
    parser.add_argument("--stage1-arch", default="burstk")
    parser.add_argument("--stage1-base", type=int, default=64)
    parser.add_argument("--stage2-checkpoint", required=True)
    parser.add_argument("--stage2-base", type=int, default=32)
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--restored-root", default="data/analog_restored")
    parser.add_argument("--warped-root", default="data/analog_warped")
    parser.add_argument("--key-variant", default="")
    parser.add_argument("--gop", type=int, default=10)
    parser.add_argument("--neighbors", default="-3,-2,-1,1,2,3")
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rates = [int(part) for part in args.rates.split(",") if part.strip()]
    offsets = tuple(int(part) for part in args.neighbors.split(",") if part.strip())
    stage1 = build_analog_model(args.stage1_arch, base=args.stage1_base,
                                num_neighbors=len(offsets), num_keys=2)
    stage2 = build_analog_model("refine", base=args.stage2_base,
                                num_neighbors=len(offsets), num_keys=2)
    model = TwoStageModel(stage1, stage2)
    stage1_payload = torch.load(args.stage1_checkpoint, map_location=device, weights_only=False)
    stage1.load_state_dict(stage1_payload["model"])
    payload = torch.load(args.stage2_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])
    model.to(device).eval()

    result = {"stage1": args.stage1_checkpoint, "stage2": args.stage2_checkpoint,
              "gop": args.gop, "rates": {}}
    for rate in rates:
        dataset = AnalogWindowDataset(
            split="test", rates=[rate], gop=args.gop, crop_size=0, train=False,
            cache_root=args.cache_root, restored_root=args.restored_root,
            warped_root=args.warped_root, use_clean_keys=True,
            neighbor_offsets=offsets, prealigned=True, preload=False,
            key_variant=args.key_variant,
        )
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, collate_fn=analog_collate)
        per_frame = {name: [] for name in ("psnr", "rmse_255", "mae_255", "ssim", "ms_ssim_std", "grad_corr", "hf_ratio")}
        with torch.no_grad():
            for batch in loader:
                noisy = batch["noisy"].to(device).float().div_(255.0)
                clean = batch["clean"].to(device).float().div_(255.0)
                prior = batch["prior"].to(device).float().div_(255.0)
                neighbors = batch["neighbors"].to(device).float().div_(255.0)
                keys = batch["keys"].to(device).float().div_(255.0)
                meta = batch["meta"].to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    output = model(noisy, neighbors, keys, meta, prior=prior)
                restored = output["restored"].float().clamp(0.0, 1.0)
                error = restored - clean
                mse = error.pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
                grad_r = sobel_magnitude(restored)
                grad_c = sobel_magnitude(clean)
                grad_corr = (grad_r * grad_c).flatten(1).sum(dim=1) / (
                    grad_r.flatten(1).norm(dim=1) * grad_c.flatten(1).norm(dim=1)
                ).clamp_min(1e-8)
                high_r = (restored - torch.nn.functional.avg_pool2d(restored, 5, 1, 2)).flatten(1).std(dim=1)
                high_c = (clean - torch.nn.functional.avg_pool2d(clean, 5, 1, 2)).flatten(1).std(dim=1)
                per_frame["psnr"].extend((10.0 * torch.log10(1.0 / mse)).cpu().tolist())
                per_frame["rmse_255"].extend((255.0 * torch.sqrt(mse)).cpu().tolist())
                per_frame["mae_255"].extend((255.0 * error.abs().flatten(1).mean(dim=1)).cpu().tolist())
                per_frame["ssim"].extend(ssim_per_sample(restored, clean).cpu().tolist())
                per_frame["ms_ssim_std"].extend(ms_ssim_std_per_sample(restored, clean).cpu().tolist())
                per_frame["grad_corr"].extend(grad_corr.cpu().tolist())
                per_frame["hf_ratio"].extend((high_r / high_c.clamp_min(1e-6)).cpu().tolist())
        values = {name: np.asarray(items) for name, items in per_frame.items()}
        psnr, ssim = values["psnr"], values["ssim"]
        result["rates"][str(rate)] = {
            "count": int(psnr.size),
            "metrics": {name: summarize(items) for name, items in values.items()},
            "acceptance": {
                "tier_b_pass_rate": float(((psnr >= 30) & (ssim >= 0.95)).mean()),
                "tier_c_pass_rate": float(((psnr >= 25) & (ssim >= 0.90)).mean()),
            },
        }
        print(f"{rate}: n={psnr.size} psnr={psnr.mean():.3f} ssim={ssim.mean():.4f}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
