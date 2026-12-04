"""Training entry point for the multi-frame window prototype.

Same objective, optimiser and validation protocol as ``train.py``; the only
differences are the data window (5 frames + 2 Clean-Keys) and the model.

    & $py .\train_window.py --data-root data/metaiot_received_dataset `
        --condition=-70dB --cache data/array_cache_severe `
        --steps 10000 --batch-size 8 --crop-size 128 --lr 0.0002 `
        --out runs/window_neg70_v1
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from losses import ms_ssim_std_per_sample, restoration_loss, ssim_per_sample
from flow_models import upsample_flow, warp_with_flow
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
    parser.add_argument("--metadata-dir", default=None)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--film", action="store_true", help="condition FiLM modulation from meta (arch v3)")
    parser.add_argument("--neighbors", default="-2,-1,1,2")
    parser.add_argument("--no-clean-keys", action="store_true")
    parser.add_argument("--arch", default="v1", choices=("v1", "v2", "v3", "v3j"))
    parser.add_argument("--neighbor-source", default="noisy", choices=("noisy", "restored"))
    parser.add_argument("--restored-cache", default=None)
    parser.add_argument("--warped-cache", default=None, help="pre-aligned reference cache (arch v3)")
    parser.add_argument("--flow-init", default=None, help="FlowNet checkpoint for arch v3j")
    parser.add_argument("--photo-weight", type=float, default=0.5, help="photometric loss weight (arch v3j)")
    parser.add_argument("--flow-smooth-weight", type=float, default=0.01, help="TV(flow) weight (arch v3j)")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ssim-weight", type=float, default=0.0, help="optional (1-SSIM) loss weight")
    parser.add_argument("--ref-dropout", type=float, default=0.0, help="probability of replacing all references with the noisy target")
    parser.add_argument("--key-shuffle-prob", type=float, default=0.0, help="probability of shuffling the Key references across the batch")
    parser.add_argument("--prior-dropout", type=float, default=0.0, help="probability of replacing the single-frame prior with the noisy target")
    parser.add_argument("--ref-mismatch", type=float, default=0.0, help="probability of replacing all references with another sample's references (sequence-level mismatch)")
    parser.add_argument("--distill-weight", type=float, default=0.0, help="weight of the specialist-teacher distillation loss (condition=='all' only)")
    parser.add_argument("--distill-teachers", default=None, help="JSON mapping condition -> teacher checkpoint (default: distill_spec.py)")
    parser.add_argument("--mix-conditions", default=None, help="comma-separated subset for --condition all (e.g. -50dB,-60dB,-70dB)")
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--val-batches", type=int, default=0, help="0 = the whole validation split")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--no-preload", action="store_true")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move(batch: dict, device: torch.device) -> dict:
    """Copy to the GPU and convert uint8 -> float in [0, 1] there."""
    moved = {
        "noisy": batch["noisy"].to(device, non_blocking=True),
        "clean": batch["clean"].to(device, non_blocking=True),
        "neighbors": batch["neighbors"].to(device, non_blocking=True),
        "meta": batch["meta"].to(device, non_blocking=True),
    }
    keys = batch.get("keys")
    moved["keys"] = keys.to(device, non_blocking=True) if keys is not None else None
    if batch.get("restored") is not None:
        moved["restored"] = batch["restored"].to(device, non_blocking=True)
    for extra in ("clean_neighbors", "clean_keys"):
        if batch.get(extra) is not None:
            moved[extra] = batch[extra].to(device, non_blocking=True)
    for key in ("condition", "sequence_id", "frame"):
        if batch.get(key) is not None:
            moved[key] = batch[key]
    for key in ("noisy", "clean", "neighbors", "keys", "restored", "clean_neighbors", "clean_keys"):
        value = moved.get(key)
        if value is not None:
            moved[key] = value.float().div_(255.0)
    return moved


@torch.no_grad()
def evaluate(model, loader, device, max_batches: int) -> dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "psnr": 0.0, "ssim": 0.0, "ms_ssim_std": 0.0}
    frames = 0
    for index, batch in enumerate(loader):
        # max_batches <= 0 evaluates the whole split: the first N batches of a
        # sequential loader are a biased slice (they cover only the earliest
        # sequences), which made "best checkpoint" selection noisy.
        if max_batches > 0 and index >= max_batches:
            break
        batch = move(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            output = model(
                batch["noisy"], batch["neighbors"], batch["keys"], batch["meta"],
                restored=batch.get("restored"),
            )
            losses = restoration_loss(output, batch["clean"], use_uncertainty="uncertainty" in output)
        restored = output["restored"].float()
        mse = (restored - batch["clean"]).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
        totals["loss"] += float(losses["loss"]) * restored.shape[0]
        totals["psnr"] += float((10.0 * torch.log10(1.0 / mse)).sum())
        totals["ssim"] += float(ssim_per_sample(restored, batch["clean"]).sum())
        totals["ms_ssim_std"] += float(ms_ssim_std_per_sample(restored, batch["clean"]).sum())
        frames += restored.shape[0]
    model.train()
    return {key: value / max(frames, 1) for key, value in totals.items()}


def apply_reference_augmentation(batch: dict, args: argparse.Namespace, device: torch.device) -> dict:
    """Simulate missing / wrong references so the gate learns to reject them.

    ``ref_dropout`` replaces every reference of a sample with its noisy target,
    ``key_shuffle_prob`` swaps the Key references across the batch (wrong Key
    order), and ``prior_dropout`` replaces the single-frame prior with the noisy
    target. Without this, a wholly useless reference set drives the model to
    21.4 dB instead of falling back to the single-frame path (see
    ``diagnose_v3_ablation.py``).
    """
    size = batch["noisy"].shape[0]
    noisy = batch["noisy"]
    if args.ref_dropout > 0:
        mask = torch.rand(size, device=device) < args.ref_dropout
        if mask.any():
            expansion = noisy[mask].unsqueeze(1)
            batch["neighbors"][mask] = expansion.expand(-1, batch["neighbors"].shape[1], -1, -1, -1)
            if batch["keys"] is not None:
                batch["keys"][mask] = expansion.expand(-1, batch["keys"].shape[1], -1, -1, -1)
    if args.key_shuffle_prob > 0 and batch["keys"] is not None:
        mask = torch.rand(size, device=device) < args.key_shuffle_prob
        if mask.any():
            permutation = torch.randperm(size, device=device)
            shuffled = batch["keys"][permutation]
            batch["keys"][mask] = shuffled[mask]
    if args.prior_dropout > 0 and batch.get("restored") is not None:
        mask = torch.rand(size, device=device) < args.prior_dropout
        if mask.any():
            batch["restored"][mask] = noisy[mask]
    if getattr(args, "ref_mismatch", 0.0) > 0:
        # sequence-level mismatch: every reference comes from another sample in
        # the batch (a different frame/sequence). The gate must learn to reject a
        # globally inconsistent reference set and fall back to the prior.
        mask = torch.rand(size, device=device) < args.ref_mismatch
        if mask.any():
            permutation = torch.randperm(size, device=device)
            batch["neighbors"][mask] = batch["neighbors"][permutation][mask]
            if batch["keys"] is not None:
                batch["keys"][mask] = batch["keys"][permutation][mask]
    return batch


def total_variation(flow: torch.Tensor) -> torch.Tensor:
    return (flow[..., :, 1:] - flow[..., :, :-1]).abs().mean() + (
        flow[..., 1:, :] - flow[..., :-1, :]
    ).abs().mean()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    offsets = [int(part) for part in args.neighbors.split(",") if part.strip()]
    if args.arch in ("v3", "v3j"):
        if not args.restored_cache:
            raise SystemExit(f"arch {args.arch} needs --restored-cache")
        if args.arch == "v3" and not args.warped_cache:
            raise SystemExit("arch v3 needs --warped-cache")
        warped_common = dict(
            data_root=args.data_root,
            condition=args.condition,
            cache=args.cache,
            warped_cache=args.warped_cache,
            restored_cache=args.restored_cache,
            metadata_dir=args.metadata_dir,
            neighbor_offsets=offsets,
            crop_size=args.crop_size,
            preload=not args.no_preload,
            prealigned=args.arch == "v3",
        )
        if args.condition == "all":
            # One model, all conditions: ``meta`` already carries the condition id
            # and the SNR, so the architecture is unchanged. Preloading is off in
            # mixed mode (eight warped caches do not fit in RAM).
            from mix_spec import MIX_SPECS
            from warped_data import MixedWarpedWindowDataset

            specs = [{**spec, "data_root": args.data_root} for spec in MIX_SPECS]
            if args.mix_conditions:
                wanted = {part.strip() for part in args.mix_conditions.split(",") if part.strip()}
                specs = [spec for spec in specs if spec["condition"] in wanted]
                if not specs:
                    raise SystemExit("--mix-conditions selected no condition")
                print(f"mixed conditions: {[spec['condition'] for spec in specs]}", flush=True)
            train_set = MixedWarpedWindowDataset(
                specs, "train", offsets, args.crop_size, True, args.metadata_dir)
            val_set = MixedWarpedWindowDataset(
                specs, "val", offsets, args.crop_size, False, args.metadata_dir)
        else:
            train_set = WarpedWindowDataset(split="train", train=True, **warped_common)
            val_set = WarpedWindowDataset(split="val", train=False, **warped_common)
    else:
        common = dict(
            data_root=args.data_root,
            condition=args.condition,
            cache=args.cache,
            metadata_dir=args.metadata_dir,
            neighbor_offsets=offsets,
            use_clean_keys=not args.no_clean_keys,
            crop_size=args.crop_size,
            preload=not args.no_preload,
            neighbor_source=args.neighbor_source,
            restored_cache=args.restored_cache,
        )
        train_set = WindowDataset(split="train", train=True, **common)
        val_set = WindowDataset(split="val", train=False, **common)
    if args.condition == "all":
        from warped_data import MixedBatchSampler

        train_loader = DataLoader(
            train_set, batch_sampler=MixedBatchSampler(train_set.groups, args.batch_size, args.seed),
            num_workers=0, pin_memory=device.type == "cuda", collate_fn=window_collate,
        )
    else:
        train_loader = DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
            num_workers=0, pin_memory=device.type == "cuda", collate_fn=window_collate,
        )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=device.type == "cuda", collate_fn=window_collate,
    )
    builders = {
        "v1": build_window_model,
        "v2": build_window_model_v2,
        "v3": build_window_model_v3,
        "v3j": build_window_model_v3j,
    }
    builder_kwargs = dict(
        base=args.base,
        num_neighbors=len(offsets),
        num_keys=0 if args.no_clean_keys else 2,
    )
    if args.arch == 'v3':
        builder_kwargs['use_film'] = args.film
    model = builders[args.arch](**builder_kwargs).to(device)
    teachers: dict[str, torch.nn.Module] = {}
    teacher_paths: dict[str, str] = {}
    if args.distill_weight > 0:
        if args.condition != "all":
            raise SystemExit("--distill-weight requires --condition all")
        if args.distill_teachers:
            teacher_paths = json.loads(Path(args.distill_teachers).read_text(encoding="utf-8"))
        else:
            from distill_spec import DISTILL_TEACHERS
            teacher_paths = DISTILL_TEACHERS
        print(f"distillation enabled (weight {args.distill_weight}, {len(teacher_paths)} teachers)", flush=True)

    def get_teacher(condition: str) -> torch.nn.Module:
        if condition not in teachers:
            path = teacher_paths.get(condition)
            if path is None:
                raise SystemExit(f"no distillation teacher for {condition}")
            teacher = builders["v3"](
                base=args.base, num_neighbors=len(offsets),
                num_keys=0 if args.no_clean_keys else 2,
            ).to(device)
            teacher.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
            teacher.eval()
            for parameter in teacher.parameters():
                parameter.requires_grad_(False)
            teachers[condition] = teacher
        return teachers[condition]
    if args.arch == "v3j" and args.flow_init:
        model.load_flow_checkpoint(args.flow_init)
        print(f"initialised the flow network from {args.flow_init}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_step = 0
    best_psnr = float("-inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"], strict=not (args.arch == "v3" and args.film))
        if "optimizer" in checkpoint and not (args.arch == "v3" and args.film):
            optimizer.load_state_dict(checkpoint["optimizer"])
            for group in optimizer.param_groups:
                group["lr"] = args.lr
        elif "optimizer" in checkpoint:
            print("skipping the optimizer state: FiLM adds new parameters", flush=True)
            for group in optimizer.param_groups:
                group["lr"] = args.lr
        start_step = int(checkpoint.get("step", 0))
        best_psnr = float(checkpoint.get("best_val_psnr", float("-inf")))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8")
    metrics_path = out_dir / "metrics.jsonl"
    iterator = iter(train_loader)
    model.train()
    last_time = time.perf_counter()
    last_step = start_step
    for step in range(start_step + 1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        batch = shared_window_crop(batch, args.crop_size, train=True)
        batch = move(batch, device)
        batch = apply_reference_augmentation(batch, args, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            output = model(
                batch["noisy"], batch["neighbors"], batch["keys"], batch["meta"],
                restored=batch.get("restored"),
                return_flows=args.arch == "v3j",
            )
            losses = restoration_loss(output, batch["clean"], use_uncertainty="uncertainty" in output)
        if args.arch == "v3j":
            # joint alignment supervision: warp the *clean* references with the
            # predicted flow and compare against the clean target
            clean_references = [batch["clean_neighbors"][:, index] for index in range(batch["clean_neighbors"].shape[1])]
            if batch.get("clean_keys") is not None:
                clean_references += [batch["clean_keys"][:, index] for index in range(batch["clean_keys"].shape[1])]
            photometric = losses["loss"].new_zeros(())
            smooth = losses["loss"].new_zeros(())
            for flow2, reference in zip(output["flows"], clean_references):
                flow_full = upsample_flow(flow2.float(), batch["clean"].shape[-2:])
                warped = warp_with_flow(reference, flow_full)
                photometric = photometric + torch.sqrt((warped - batch["clean"]).pow(2) + 1e-6).mean()
                smooth = smooth + total_variation(flow2.float())
            photometric = photometric / max(len(clean_references), 1)
            smooth = smooth / max(len(clean_references), 1)
            losses["photometric"] = photometric.detach()
            losses["loss"] = losses["loss"] + args.photo_weight * photometric + args.flow_smooth_weight * smooth
        if args.ssim_weight:
            # keep the SSIM term fully in float32: under autocast the 11x11
            # window convolutions overflow and the GradScaler then skips every
            # optimizer step (silently, with a finite loss).
            from losses import ssim_loss

            ssim_term = ssim_loss(output["restored"].float(), batch["clean"].float())
            losses["ssim_term"] = ssim_term.detach()
            losses["loss"] = losses["loss"] + args.ssim_weight * ssim_term
        if args.distill_weight > 0:
            conditions = batch.get("condition") or []
            if not conditions or len(set(conditions)) != 1:
                raise SystemExit("distillation expects single-condition batches")
            teacher = get_teacher(conditions[0])
            with torch.no_grad(), torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
            ):
                teacher_output = teacher(
                    batch["noisy"], batch["neighbors"], batch["keys"], batch["meta"],
                    restored=batch.get("restored"),
                )["restored"].float()
            distill = torch.sqrt(
                (output["restored"].float() - teacher_output).pow(2) + 1e-6
            ).mean()
            losses["distill"] = distill.detach()
            losses["loss"] = losses["loss"] + args.distill_weight * distill
        scaler.scale(losses["loss"]).backward()
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % 50 == 0 or step == args.steps:
            now = time.perf_counter()
            elapsed = max(now - last_time, 1e-6)
            steps_logged = max(step - last_step, 1)
            last_time, last_step = now, step
            record = {
                "step": step,
                "loss": float(losses["loss"].detach().cpu()),
                "rec": float(losses["rec"].detach().cpu()),
                "gradient": float(losses["gradient"].detach().cpu()),
                "multiscale": float(losses["multiscale"].detach().cpu()),
                "img_per_sec": steps_logged * args.batch_size / elapsed,
                "sec_per_step": elapsed / steps_logged,
            }
            if "uncertainty" in losses:
                record["uncertainty"] = float(losses["uncertainty"].detach().cpu())
            if "ssim_term" in losses:
                record["ssim_term"] = float(losses["ssim_term"].detach().cpu())
            if "distill" in losses:
                record["distill"] = float(losses["distill"].detach().cpu())
            if "photometric" in losses:
                record["photometric"] = float(losses["photometric"].detach().cpu())
            if "reference_weights" in output:
                record["reference_weights"] = [round(float(w), 3) for w in output["reference_weights"].mean(dim=0).cpu()]
            if step % args.eval_every == 0 or step == args.steps:
                record["val"] = evaluate(model, val_loader, device, args.val_batches)
                if record["val"]["psnr"] > best_psnr:
                    best_psnr = record["val"]["psnr"]
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "args": vars(args),
                            "best_val_psnr": best_psnr,
                            "step": step,
                        },
                        out_dir / "best.pt",
                    )
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps(record, ensure_ascii=False), flush=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "args": vars(args),
        "best_val_psnr": best_psnr,
        "step": args.steps,
    }
    torch.save(payload, out_dir / "last.pt")
    # A continuation run can finish without ever beating the resumed best (common
    # for short robustness fine-tunes, where the augmentation trades a little
    # clean PSNR for robustness). Keep a best.pt in that case so downstream
    # evaluation always has a checkpoint; it is the final model.
    if not (out_dir / "best.pt").exists():
        torch.save(payload, out_dir / "best.pt")
        print("no validation improvement over the resumed best; best.pt = final model", flush=True)


if __name__ == "__main__":
    main()
