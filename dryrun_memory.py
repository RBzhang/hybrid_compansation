from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import MetaIoTFrameDataset, add_batch_key_diffs, collate_records
from losses import restoration_loss
from models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--model", default="warp", choices=("nafnet", "b0", "b1", "b2", "b3", "b4", "ref", "b5", "kfm", "warp", "refwarp", "b6"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--condition", default="0dB")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cache-size", type=int, default=1024)
    parser.add_argument("--array-cache-root", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    dataset = MetaIoTFrameDataset(
        args.data_root,
        split="train",
        crop_size=args.crop_size,
        train=True,
        conditions=[args.condition],
        compute_key_diffs=False,
        load_keys=args.model not in {"b0", "nafnet"},
        cache_size=args.cache_size,
        array_cache_root=args.array_cache_root,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        collate_fn=collate_records,
        drop_last=True,
    )
    batch = next(iter(loader))
    model = build_model(args.model, base=args.base).to(device)
    model.train()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    noisy = batch["noisy"].to(device, non_blocking=True)
    clean = batch["clean"].to(device, non_blocking=True)
    prev_key = batch["prev_key"].to(device, non_blocking=True)
    next_key = batch["next_key"].to(device, non_blocking=True)
    meta = batch["meta"].to(device, non_blocking=True)
    if args.model in {"b3", "b4", "ref", "b5", "warp", "refwarp", "b6"}:
        diff_batch = {
            "noisy": noisy,
            "prev_key": prev_key,
            "next_key": next_key,
            "meta": meta,
        }
        add_batch_key_diffs(diff_batch)
        meta = diff_batch["meta"]
    with torch.autocast(
        device_type=device.type,
        dtype=torch.float16 if device.type == "cuda" else torch.float32,
        enabled=device.type == "cuda",
    ):
        output = model(noisy, prev_key, next_key, meta)
        losses = restoration_loss(output, clean, use_uncertainty=args.model in {"b3", "b4", "ref", "b5", "warp", "refwarp", "b6"})
    losses["loss"].backward()
    memory = None
    if device.type == "cuda":
        memory = torch.cuda.max_memory_allocated(device) / 1024**3
    result = {
        "model": args.model,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "batch_size": args.batch_size,
        "crop_size": args.crop_size,
        "input_shape": list(noisy.shape),
        "output_shape": list(output["restored"].shape),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "peak_memory_gib": memory,
        "loss": float(losses["loss"].detach().cpu()),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
