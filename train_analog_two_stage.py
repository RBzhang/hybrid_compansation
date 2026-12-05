r"""Two-stage analog restoration: frozen burst output -> Key-gated refiner.

Stage 1 is the best burst model (base 64, six neighbours, GOP Keys).  Stage 2 is a
small NAFNet that sees the stage-1 image, the noisy frame, the prior and the two
Keys together with their absolute difference to the stage-1 image (an explicit
per-pixel reliability cue), and adds a residual.

    conda run -n kun python train_analog_two_stage.py `
        --stage1-checkpoint runs\analog_burstk6_base64_48k_ssim_v1\best_ema.pt `
        --stage1-base 64 --stage2-base 32 --gop 10 --neighbors=-3,-2,-1,1,2,3 `
        --steps 12000 --batch-size 12 --crop-size 160 --out runs\analog_twostage_v1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from analog_data import AnalogWindowDataset, analog_collate
from analog_models import build_analog_model, count_parameters
from losses import ssim_loss
from train_analog import (
    evaluate,
    highfreq_loss,
    move,
    restoration_loss,
    seed_everything,
    spectral_loss,
)


class TwoStageModel(torch.nn.Module):
    def __init__(self, stage1: torch.nn.Module, stage2: torch.nn.Module):
        super().__init__()
        self.stage1 = stage1
        self.stage2 = stage2
        for parameter in self.stage1.parameters():
            parameter.requires_grad_(False)

    def forward(self, noisy, neighbors=None, keys=None, meta=None, prior=None, ref_masks=None):
        with torch.no_grad():
            stage1 = self.stage1(
                noisy, neighbors, keys, meta, prior=prior, ref_masks=ref_masks
            )["restored"]
        return self.stage2(
            stage1.detach(), noisy, keys, meta, prior=prior, ref_masks=ref_masks
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-checkpoint", required=True)
    parser.add_argument("--stage1-arch", default="burstk")
    parser.add_argument("--stage1-base", type=int, default=64)
    parser.add_argument("--stage2-base", type=int, default=32)
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--restored-root", default="data/analog_restored")
    parser.add_argument("--warped-root", default="data/analog_warped")
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--gop", type=int, default=10)
    parser.add_argument("--neighbors", default="-3,-2,-1,1,2,3")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--crop-size", type=int, default=160)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hf-weight", type=float, default=0.1)
    parser.add_argument("--fft-weight", type=float, default=0.05)
    parser.add_argument("--ssim-weight", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=3000)
    parser.add_argument("--val-batches", type=int, default=0)
    parser.add_argument("--val-crop-size", type=int, default=128)
    parser.add_argument("--val-batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--resume", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    rates = tuple(int(part) for part in args.rates.split(",") if part.strip())
    offsets = tuple(int(part) for part in args.neighbors.split(",") if part.strip())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    common = dict(
        rates=rates, gop=args.gop, cache_root=args.cache_root,
        restored_root=args.restored_root, warped_root=args.warped_root,
        neighbor_offsets=offsets, prealigned=True, preload=False, use_clean_keys=True,
    )
    train_set = AnalogWindowDataset(split="train", crop_size=args.crop_size, train=True, **common)
    val_set = AnalogWindowDataset(
        split="val", crop_size=args.val_crop_size, train=False, **common
    )
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=0,
        pin_memory=device.type == "cuda", drop_last=True, collate_fn=analog_collate,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.val_batch_size, shuffle=False, num_workers=0,
        pin_memory=device.type == "cuda", collate_fn=analog_collate,
    )
    print(f"train samples {len(train_set)} val samples {len(val_set)}", flush=True)

    stage1 = build_analog_model(
        args.stage1_arch, base=args.stage1_base, num_neighbors=len(offsets), num_keys=2
    )
    checkpoint = torch.load(args.stage1_checkpoint, map_location=device, weights_only=False)
    stage1.load_state_dict(checkpoint["model"])
    stage2 = build_analog_model("refine", base=args.stage2_base, num_neighbors=len(offsets), num_keys=2)
    model = TwoStageModel(stage1, stage2).to(device)
    print(
        f"stage1 {count_parameters(stage1)/1e6:.2f} M (frozen), stage2 {count_parameters(stage2)/1e6:.2f} M",
        flush=True,
    )
    if args.resume:
        payload = torch.load(args.resume, map_location=device, weights_only=False)
        stage2.load_state_dict(payload["model"])
        print(f"resumed stage2 from {args.resume}", flush=True)

    optimizer = torch.optim.AdamW(stage2.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_psnr = float("-inf")
    started = time.perf_counter()
    record_path = out_dir / "metrics.jsonl"
    record_file = record_path.open("a", encoding="utf-8")

    train_iter = iter(train_loader)
    for step in range(1, args.steps + 1):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        moved = move(batch, device, True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            output = model(
                moved["noisy"], moved["neighbors"], moved["keys"], moved["meta"],
                prior=moved["prior"], ref_masks=moved.get("ref_masks"),
            )
            losses = restoration_loss(output, moved["clean"], use_uncertainty=False)
            if args.hf_weight:
                term = highfreq_loss(output["restored"].float(), moved["clean"].float())
                losses["hf"] = term.detach()
                losses["loss"] = losses["loss"] + args.hf_weight * term
            if args.fft_weight:
                term = spectral_loss(output["restored"], moved["clean"])
                losses["fft"] = term.detach()
                losses["loss"] = losses["loss"] + args.fft_weight * term
            if args.ssim_weight:
                term = ssim_loss(output["restored"].float(), moved["clean"].float())
                losses["ssim_term"] = term.detach()
                losses["loss"] = losses["loss"] + args.ssim_weight * term
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(losses["loss"]).backward()
        scaler.step(optimizer)
        scaler.update()

        if step % 50 == 0 or step == 1:
            elapsed = time.perf_counter() - started
            record = {
                "step": step,
                "loss": float(losses["loss"].detach().cpu()),
                "rec": float(losses["rec"].detach().cpu()),
                "img_per_sec": args.batch_size * step / elapsed,
            }
            for key in ("hf", "fft", "ssim_term"):
                if key in losses:
                    record[key] = float(losses[key].cpu())
            print(json.dumps(record), flush=True)
            record_file.write(json.dumps(record) + "\n")
            record_file.flush()

        if step % args.eval_every == 0 or step == args.steps:
            record = {"step": step}
            record["val"] = evaluate(model, val_loader, device, True, args.val_batches)
            print(json.dumps(record), flush=True)
            record_file.write(json.dumps(record) + "\n")
            record_file.flush()
            if record["val"]["psnr"] > best_psnr:
                best_psnr = record["val"]["psnr"]
                torch.save(
                    {"model": model.state_dict(), "args": vars(args),
                     "best_val_psnr": best_psnr, "step": step},
                    out_dir / "best.pt",
                )
    record_file.close()
    print(f"done in {time.perf_counter() - started:.0f}s best_val={best_psnr:.3f}", flush=True)


if __name__ == "__main__":
    main()

