r"""Average the outputs of two window-v3 checkpoints and evaluate the ensemble.

Two independently seeded runs of the same configuration differ by a small amount;
averaging their restored frames usually buys a few hundredths of a dB for free and
is a simple way to use the seed variance instead of fighting it.

    & $py .\evaluate_ensemble.py --condition wireless `
        --cache data/array_cache_severe `
        --restored-cache data/array_cache_restored_nafnet_wireless `
        --warped-cache data/array_cache_warped_nafnet_wireless `
        --checkpoint runs/.../best.pt --checkpoint runs/.../best.pt `
        --out runs/ensemble/test_best.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from losses import ms_ssim_std_per_sample, ssim_per_sample
from warped_data import WarpedWindowDataset
from window_data import window_collate
from window_models_v3 import build_window_model_v3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/metaiot_received_dataset")
    parser.add_argument("--condition", default="wireless")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--restored-cache", required=True)
    parser.add_argument("--warped-cache", required=True)
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--weight", action="append", type=float, default=None)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--neighbors", default="-2,-1,1,2")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--samples-out", default=None)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    offsets = [int(part) for part in args.neighbors.split(",") if part.strip()]
    dataset = WarpedWindowDataset(
        data_root=args.data_root,
        split=args.split,
        condition=args.condition,
        cache=args.cache,
        warped_cache=args.warped_cache,
        restored_cache=args.restored_cache,
        neighbor_offsets=offsets,
        crop_size=0,
        train=False,
        prealigned=True,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
        pin_memory=torch.cuda.is_available(), collate_fn=window_collate,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = []
    for path in args.checkpoint:
        model = build_window_model_v3(base=args.base, num_neighbors=len(offsets), num_keys=2).to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
        model.eval()
        models.append(model)
    weights = args.weight or [1.0] * len(models)
    total = sum(weights)
    weights = [weight / total for weight in weights]

    psnr_values, ssim_values, ms_values, grad_values = [], [], [], []
    samples = []
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
            noisy = batch["noisy"].float().div_(255.0)
            clean = batch["clean"].float().div_(255.0)
            neighbors = batch["neighbors"].float().div_(255.0)
            keys = batch["keys"].float().div_(255.0)
            prior = batch["restored"].float().div_(255.0)
            fused = None
            for weight, model in zip(weights, models):
                output = model(noisy, neighbors, keys, batch["meta"], restored=prior)["restored"].float()
                fused = output * weight if fused is None else fused + output * weight
            error = fused - clean
            mse = error.pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
            psnr = 10.0 * torch.log10(1.0 / mse)
            ssim = ssim_per_sample(fused, clean)
            ms = ms_ssim_std_per_sample(fused, clean)
            psnr_values.append(psnr.cpu().numpy())
            ssim_values.append(ssim.cpu().numpy())
            ms_values.append(ms.cpu().numpy())
            for index in range(fused.shape[0]):
                samples.append({
                    "sequence_id": int(batch["sequence_id"][index]),
                    "frame": int(batch["frame"][index]),
                    "condition": args.condition,
                    "psnr": float(psnr[index]),
                    "ssim": float(ssim[index]),
                    "ms_ssim_std": float(ms[index]),
                })
    psnr = np.concatenate(psnr_values)
    ssim = np.concatenate(ssim_values)
    ms = np.concatenate(ms_values)
    result = {
        "condition": args.condition,
        "split": args.split,
        "checkpoints": args.checkpoint,
        "weights": weights,
        "count": int(psnr.size),
        "metrics": {
            "psnr": {"mean": float(psnr.mean()), "p5": float(np.percentile(psnr, 5))},
            "ssim": {"mean": float(ssim.mean()), "p5": float(np.percentile(ssim, 5))},
            "ms_ssim_std": {"mean": float(ms.mean())},
        },
        "acceptance": {
            "tier_a_pass_rate": float(np.mean((psnr >= 35) & (ssim >= 0.98))),
            "tier_b_pass_rate": float(np.mean((psnr >= 30) & (ssim >= 0.95))),
            "tier_c_pass_rate": float(np.mean((psnr >= 25) & (ssim >= 0.90))),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.samples_out:
        Path(args.samples_out).parent.mkdir(parents=True, exist_ok=True)
        with Path(args.samples_out).open("w", encoding="utf-8") as handle:
            for row in samples:
                handle.write(json.dumps(row) + "\n")
    print(
        f"ensemble of {len(models)}: psnr={result['metrics']['psnr']['mean']:.3f} "
        f"ssim={result['metrics']['ssim']['mean']:.4f} "
        f"tierC={result['acceptance']['tier_c_pass_rate']:.1%} "
        f"tierB={result['acceptance']['tier_b_pass_rate']:.1%}"
    )


if __name__ == "__main__":
    main()
