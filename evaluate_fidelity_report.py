r"""Fidelity gap between restored frames and the original clean frames.

Measures, per frame and per run:

* ``psnr_db``      — 10*log10(1/MSE), peak = 1 (identical to the 8-bit convention)
* ``rmse_255``     — RMSE expressed in 8-bit grey levels
* ``mae_255``      — mean absolute error in 8-bit grey levels
* ``ssim``         — 11x11 Gaussian SSIM
* ``ms_ssim_std``  — standard MS-SSIM (5 scales, weighted geometric mean)
* ``grad_corr``    — cosine similarity of Sobel gradient magnitudes (edge structure)
* ``hf_ratio``     — high-frequency energy ratio restored/clean (1.0 = same texture
                     energy, <1 = over-smoothed, >1 = residual noise)

It then applies three acceptance frameworks to every frame and reports pass rates,
distribution tails and worst frames. Runs are declared in a JSON file so one
process can evaluate many checkpoints without spawning subprocesses.

Example
-------
    & $py .\evaluate_fidelity_report.py `
        --data-root data/metaiot_received_dataset `
        --runs-json runs/fidelity_2026_11_25/runs.json `
        --out runs/fidelity_2026_11_25/fidelity_full_frame.json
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

KEY_DIFF_MODELS = {"b3", "b4", "ref", "b5", "warp", "refwarp", "b6"}

# Three acceptance frameworks asked for by the project owner.
ACCEPTANCE = {
    "tiered": {
        "description": "通用三档分级：近无损 / 良好 / 可接受",
        "tiers": [
            {"name": "A 近无损", "psnr_db": 35.0, "ssim": 0.98},
            {"name": "B 良好", "psnr_db": 30.0, "ssim": 0.95},
            {"name": "C 可接受", "psnr_db": 25.0, "ssim": 0.90},
        ],
    },
    "host_visual": {
        "description": "主机视觉（人眼观看）：PSNR>=30 dB 且 SSIM>=0.95 视为看不出差异",
        "tiers": [{"name": "看不出差异", "psnr_db": 30.0, "ssim": 0.95}],
    },
    "downstream": {
        "description": "下游任务可用：结构保真度门槛（不设 PSNR 硬门槛）",
        "tiers": [
            {"name": "结构可用", "ssim": 0.90, "ms_ssim_std": 0.95, "grad_corr": 0.90},
        ],
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--runs-json", required=True)
    parser.add_argument("--metadata-dir", default=None)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--crop-size", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--samples-dir", default=None, help="write per-frame jsonl dumps here")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def sobel_magnitude(image: torch.Tensor) -> torch.Tensor:
    kernel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=image.device, dtype=image.dtype
    ).view(1, 1, 3, 3)
    kernel_y = kernel_x.transpose(-1, -2)
    grad_x = FF.conv2d(image, kernel_x, padding=1)
    grad_y = FF.conv2d(image, kernel_y, padding=1)
    return torch.sqrt(grad_x * grad_x + grad_y * grad_y + 1e-12)


def high_pass(image: torch.Tensor) -> torch.Tensor:
    return image - FF.avg_pool2d(image, kernel_size=5, stride=1, padding=2)


def residual_decomposition(error: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split the error energy into a low-frequency part and the rest.

    The low-frequency part is obtained by 8x average pooling and nearest-neighbour
    upsampling, which approximates the residual energy below 1/8 of Nyquist.
    Returns ``(low_freq_share, bias_255)`` per sample.
    """
    pooled = FF.avg_pool2d(error, kernel_size=8, stride=8)
    upsampled = FF.interpolate(pooled, size=error.shape[-2:], mode="nearest")
    total = error.pow(2).flatten(1).mean(dim=1).clamp_min(1e-12)
    low = upsampled.pow(2).flatten(1).mean(dim=1)
    return (low / total).clamp(0.0, 1.0), 255.0 * error.flatten(1).mean(dim=1)


def summarize(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "median": float(np.median(values)),
        "p5": float(np.percentile(values, 5)),
        "p95": float(np.percentile(values, 95)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def apply_acceptance(per_frame: dict[str, np.ndarray]) -> dict[str, object]:
    report: dict[str, object] = {}
    for framework, spec in ACCEPTANCE.items():
        passes: dict[str, np.ndarray] = {}
        for tier in spec["tiers"]:
            mask = np.ones_like(per_frame["psnr_db"], dtype=bool)
            for metric, threshold in tier.items():
                if metric == "name":
                    continue
                mask &= per_frame[metric] >= threshold
            passes[tier["name"]] = mask
        any_pass = np.zeros_like(per_frame["psnr_db"], dtype=bool)
        for mask in passes.values():
            any_pass |= mask
        report[framework] = {
            "description": spec["description"],
            "tiers": [
                {
                    "name": tier["name"],
                    "rules": {key: value for key, value in tier.items() if key != "name"},
                    "pass_count": int(passes[tier["name"]].sum()),
                    "pass_rate": float(passes[tier["name"]].mean()),
                }
                for tier in spec["tiers"]
            ],
            "any_tier_pass_rate": float(any_pass.mean()),
            "unacceptable_rate": float(1.0 - any_pass.mean()),
        }
    return report


def run_one(args: argparse.Namespace, spec: dict, device: torch.device) -> dict[str, object]:
    dataset = MetaIoTFrameDataset(
        args.data_root,
        split=args.split,
        crop_size=args.crop_size,
        train=False,
        conditions=[spec["condition"]],
        compute_key_diffs=False,
        load_keys=spec["model"] not in {"b0", "nafnet"},
        cache_size=1024,
        array_cache_root=spec.get("array_cache_root"),
        key_source=spec.get("key_source", "noisy"),
        non_key_only=True,
        metadata_dir=args.metadata_dir,
        preload_arrays=bool(spec.get("preload_arrays", False)),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_records,
    )
    model = build_model(spec["model"], base=args.base).to(device)
    checkpoint = torch.load(spec["checkpoint"], map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    collected: dict[str, list[float]] = {
        name: []
        for name in ("psnr_db", "rmse_255", "mae_255", "ssim", "ms_ssim_std", "grad_corr", "hf_ratio", "bias_255", "noise_255", "lowfreq_share", "input_psnr")
    }
    locations: list[tuple[int, int]] = []
    with torch.no_grad():
        for batch in loader:
            noisy = batch["noisy"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)
            prev_key = batch["prev_key"].to(device, non_blocking=True)
            next_key = batch["next_key"].to(device, non_blocking=True)
            meta = batch["meta"].to(device, non_blocking=True)
            if spec["model"] in KEY_DIFF_MODELS:
                diff_batch = {"noisy": noisy, "prev_key": prev_key, "next_key": next_key, "meta": meta}
                add_batch_key_diffs(diff_batch)
                meta = diff_batch["meta"]
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.float32,
                enabled=device.type == "cuda",
            ):
                output = model(noisy, prev_key, next_key, meta)
            restored = output["restored"].float().clamp(0.0, 1.0)
            clean_f = clean.float()
            error = restored - clean_f
            mse = error.pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
            input_mse = (noisy.float() - clean_f).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
            grad_restored = sobel_magnitude(restored)
            grad_clean = sobel_magnitude(clean_f)
            dot = (grad_restored * grad_clean).flatten(1).sum(dim=1)
            norm = grad_restored.flatten(1).norm(dim=1) * grad_clean.flatten(1).norm(dim=1)
            grad_corr = (dot / norm.clamp_min(1e-8)).clamp(-1.0, 1.0)
            hf_restored = high_pass(restored).flatten(1).std(dim=1)
            hf_clean = high_pass(clean_f).flatten(1).std(dim=1)
            hf_ratio = hf_restored / hf_clean.clamp_min(1e-6)
            lowfreq_share, bias_255 = residual_decomposition(error)

            collected["psnr_db"].extend((10.0 * torch.log10(1.0 / mse)).cpu().tolist())
            collected["rmse_255"].extend((255.0 * torch.sqrt(mse)).cpu().tolist())
            collected["mae_255"].extend((255.0 * error.abs().flatten(1).mean(dim=1)).cpu().tolist())
            collected["ssim"].extend(ssim_per_sample(restored, clean_f).cpu().tolist())
            collected["ms_ssim_std"].extend(ms_ssim_std_per_sample(restored, clean_f).cpu().tolist())
            collected["grad_corr"].extend(grad_corr.cpu().tolist())
            collected["hf_ratio"].extend(hf_ratio.cpu().tolist())
            collected["bias_255"].extend(bias_255.cpu().tolist())
            collected["noise_255"].extend((255.0 * error.flatten(1).std(dim=1, unbiased=False)).cpu().tolist())
            collected["lowfreq_share"].extend(lowfreq_share.cpu().tolist())
            collected["input_psnr"].extend((10.0 * torch.log10(1.0 / input_mse)).cpu().tolist())
            locations.extend(zip(batch["sequence_id"], batch["frame"]))

    per_frame = {name: np.asarray(values, dtype=np.float64) for name, values in collected.items()}
    if args.samples_dir:
        samples_dir = Path(args.samples_dir)
        samples_dir.mkdir(parents=True, exist_ok=True)
        path = samples_dir / f"{spec['label'].replace(' ', '_')}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for index, (sequence_id, frame) in enumerate(locations):
                handle.write(
                    json.dumps(
                        {
                            "sequence_id": int(sequence_id),
                            "frame": int(frame),
                            "condition": spec["condition"],
                            **{name: float(values[index]) for name, values in per_frame.items()},
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    order = np.argsort(per_frame["psnr_db"])
    worst = [
        {
            "sequence_id": int(locations[index][0]),
            "frame": int(locations[index][1]),
            "psnr_db": float(per_frame["psnr_db"][index]),
            "ssim": float(per_frame["ssim"][index]),
        }
        for index in order[:3]
    ]
    best = [
        {
            "sequence_id": int(locations[index][0]),
            "frame": int(locations[index][1]),
            "psnr_db": float(per_frame["psnr_db"][index]),
            "ssim": float(per_frame["ssim"][index]),
        }
        for index in order[-3:][::-1]
    ]
    return {
        "label": spec["label"],
        "condition": spec["condition"],
        "model": spec["model"],
        "checkpoint": spec["checkpoint"],
        "trained_on": spec.get("trained_on", spec["condition"]),
        "note": spec.get("note", ""),
        "count": int(per_frame["psnr_db"].size),
        "metrics": {
            name: summarize(values)
            for name, values in per_frame.items()
            if name != "input_psnr"
        },
        "input_psnr": summarize(per_frame["input_psnr"]),
        "acceptance": apply_acceptance(per_frame),
        "worst_frames": worst,
        "best_frames": best,
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    specs = json.loads(Path(args.runs_json).read_text(encoding="utf-8"))
    report = {
        "protocol": {
            "split": args.split,
            "crop_size": args.crop_size,
            "full_frame": args.crop_size <= 0,
            "metadata": args.metadata_dir or "<data-root>/metadata (corrected 2026-11-25)",
            "non_key_only": True,
            "metric_note": "PSNR/RMSE use peak=1 on the evaluated region; rmse_255/mae_255 are 8-bit grey levels",
        },
        "acceptance_criteria": ACCEPTANCE,
        "runs": [],
    }
    for spec in specs:
        print(f"== {spec['label']} ({spec['condition']}, {spec['model']})", flush=True)
        report["runs"].append(run_one(args, spec, device))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
