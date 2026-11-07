from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import MetaIoTFrameDataset, add_batch_key_diffs, collate_records
from losses import restoration_loss
from models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--model", default="b0", choices=("nafnet", "b0", "b1", "b2", "b3", "b4", "ref", "b5", "warp", "refwarp", "b6"))
    parser.add_argument("--condition", default="0dB")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--val-batches", type=int, default=32)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cache-size", type=int, default=1024)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--array-cache-root", default=None)
    parser.add_argument("--key-source", choices=("noisy", "clean"), default="noisy")
    parser.add_argument("--non-key-only", action="store_true")
    parser.add_argument("--resume", default=None)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_batch(batch: dict, device: torch.device, add_key_diffs: bool = False) -> dict:
    moved = dict(batch)
    for key in ("noisy", "clean", "prev_key", "next_key", "meta"):
        moved[key] = batch[key].to(device, non_blocking=True)
    if add_key_diffs:
        add_batch_key_diffs(moved)
    return moved


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    max_batches: int,
    add_key_diffs: bool = False,
) -> dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "mae": 0.0, "psnr": 0.0, "ssim": 0.0, "ms_ssim": 0.0}
    count = 0
    for batch_index, batch in enumerate(loader):
        if batch_index >= max_batches:
            break
        batch = move_batch(batch, device, add_key_diffs=add_key_diffs)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16 if device.type == "cuda" else torch.float32,
            enabled=device.type == "cuda",
        ):
            output = model(batch["noisy"], batch["prev_key"], batch["next_key"], batch["meta"])
            losses = restoration_loss(output, batch["clean"], use_uncertainty="uncertainty" in output)
        mse = (output["restored"] - batch["clean"]).pow(2).mean().clamp_min(1e-10)
        totals["loss"] += float(losses["loss"])
        totals["mae"] += float((output["restored"] - batch["clean"]).abs().mean())
        totals["psnr"] += float(10.0 * torch.log10(1.0 / mse))
        from losses import ms_ssim_score, ssim_score
        totals["ssim"] += float(ssim_score(output["restored"], batch["clean"]))
        totals["ms_ssim"] += float(ms_ssim_score(output["restored"], batch["clean"]))
        count += 1
    model.train()
    return {key: value / max(count, 1) for key, value in totals.items()}


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    train_set = MetaIoTFrameDataset(
        args.data_root,
        split="train",
        crop_size=args.crop_size,
        train=True,
        conditions=None if args.condition == "all" else [args.condition],
        compute_key_diffs=False,
        load_keys=args.model not in {"b0", "nafnet"},
        cache_size=args.cache_size,
        array_cache_root=args.array_cache_root,
        key_source=args.key_source,
        non_key_only=args.non_key_only,
    )
    val_set = MetaIoTFrameDataset(
        args.data_root,
        split="val",
        crop_size=args.crop_size,
        train=False,
        conditions=None if args.condition == "all" else [args.condition],
        compute_key_diffs=False,
        load_keys=args.model not in {"b0", "nafnet"},
        cache_size=args.cache_size,
        array_cache_root=args.array_cache_root,
        key_source=args.key_source,
        non_key_only=args.non_key_only,
    )
    loader_options = {
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "collate_fn": collate_records,
    }
    if args.workers > 0:
        loader_options["persistent_workers"] = True
        loader_options["prefetch_factor"] = args.prefetch_factor
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        **loader_options,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        **loader_options,
    )
    model = build_model(args.model, base=args.base).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_step = 0
    resumed_best_val_psnr = float("-inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
            for param_group in optimizer.param_groups:
                param_group["lr"] = args.lr
        start_step = int(checkpoint.get("step", 0))
        resumed_best_val_psnr = float(checkpoint.get("best_val_psnr", float("-inf")))
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(
        json.dumps(vars(args), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    metrics_path = output_dir / "metrics.jsonl"
    iterator = iter(train_loader)
    start = time.perf_counter()
    best_val_psnr = resumed_best_val_psnr
    model.train()
    for step in range(start_step + 1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        batch = move_batch(batch, device, add_key_diffs=args.model in {"b3", "b4", "ref", "b5", "warp", "refwarp", "b6"})
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16 if device.type == "cuda" else torch.float32,
            enabled=device.type == "cuda",
        ):
            output = model(batch["noisy"], batch["prev_key"], batch["next_key"], batch["meta"])
            losses = restoration_loss(output, batch["clean"], use_uncertainty="uncertainty" in output)
        scaler.scale(losses["loss"]).backward()
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % 50 == 0 or step == args.steps:
            elapsed = max(time.perf_counter() - start, 1e-6)
            record = {
                "step": step,
                "loss": float(losses["loss"].detach().cpu()),
                "rec": float(losses["rec"].detach().cpu()),
                "gradient": float(losses["gradient"].detach().cpu()),
                "img_per_sec": step * args.batch_size / elapsed,
            }
            if step % args.eval_every == 0 or step == args.steps:
                record["val"] = evaluate(
                    model,
                    val_loader,
                    device,
                    args.val_batches,
                    add_key_diffs=args.model in {"b3", "b4", "ref", "b5", "warp", "refwarp", "b6"},
                )
                val_psnr = record["val"]["psnr"]
                if val_psnr > best_val_psnr:
                    best_val_psnr = val_psnr
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "model_name": args.model,
                            "base": args.base,
                            "args": vars(args),
                            "best_val_psnr": best_val_psnr,
                            "step": step,
                        },
                        output_dir / "best.pt",
                    )
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps(record, ensure_ascii=False), flush=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_name": args.model,
            "base": args.base,
            "args": vars(args),
        },
        output_dir / "last.pt",
    )


if __name__ == "__main__":
    main()
