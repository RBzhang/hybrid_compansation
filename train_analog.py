r"""Train the analog-data restoration models from scratch.

Two stages, mirroring the KFM two-pass pipeline but for the measured link:

    python train_analog.py --arch nafnet ...   # single-frame prior
    python train_analog.py --arch v3 ...       # multi-reference fusion

The model sees all five pixel rates in one run: rate and layout conditioning
(see ``analog_models.py``) lets a single checkpoint cover 100-500 kSPS, which
was an explicit open problem of the synthetic-data baseline.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from analog_data import AnalogWindowDataset, META_DIM, analog_collate, split_counts
from analog_key_augment import block_drop, noise, occlude, quantize, rotate, shift
from analog_models import build_analog_model, count_parameters
from losses import ms_ssim_std_per_sample, restoration_loss, ssim_per_sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="analog", choices=("analog", "xiph"),
                        help="analog = REDS-based capture; xiph = Xiph CIF/SIF capture")
    parser.add_argument("--fold", type=int, default=None,
                        help="xiph: use fold N of xiph_folds.json instead of the 18/7/7 split")
    parser.add_argument("--arch", default="nafnet", choices=("nafnet", "vanilla", "b0", "v3", "v3j", "burst", "burstk"))
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--restored-root", default="data/analog_restored")
    parser.add_argument("--warped-root", default="data/analog_warped")
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--gop", type=int, default=5)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--neighbors", default="-1,1")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ssim-weight", type=float, default=0.0)
    parser.add_argument("--hf-weight", type=float, default=0.1)
    parser.add_argument("--fft-weight", type=float, default=0.0, help="spectral-amplitude L1 weight (frequency-domain / deconvolution prior)")
    parser.add_argument("--ref-dropout", type=float, default=0.0)
    parser.add_argument("--key-shuffle-prob", type=float, default=0.0)
    parser.add_argument("--prior-dropout", type=float, default=0.0)
    parser.add_argument("--ref-mismatch", type=float, default=0.0)
    parser.add_argument("--key-degrade", action="store_true",
                        help="degradation-aware training: corrupt the GOP Keys on the fly")
    parser.add_argument("--key-noise-prob", type=float, default=0.5,
                        help="probability that one sample's Keys receive Gaussian noise")
    parser.add_argument("--key-noise-psnr", default="20,40",
                        help="uniform range (low,high dB) the Key noise level is drawn from")
    parser.add_argument("--key-quant-prob", type=float, default=0.3,
                        help="probability that one sample's Keys are quantised")
    parser.add_argument("--key-quant-bits", default="3,7",
                        help="uniform integer range (low,high bits) for Key quantisation")
    parser.add_argument("--key-drop-prob", type=float, default=0.3,
                        help="probability that one sample's Keys lose 8x8 blocks")
    parser.add_argument("--key-drop-fraction", default="0.0,0.25",
                        help="uniform range of block-loss fraction when it fires")
    parser.add_argument("--key-shift-prob", type=float, default=0.3,
                        help="probability that one sample's Keys are translated by +-1 px")
    parser.add_argument("--key-rotate-prob", type=float, default=0.2,
                        help="probability that one sample's Keys are rotated by +-0.5 deg")
    parser.add_argument("--key-occlude-prob", type=float, default=0.2,
                        help="probability that one sample's Keys lose one occluding square")
    parser.add_argument("--key-occlude-fraction", default="0.05,0.3",
                        help="uniform range of occluded area when it fires")
    parser.add_argument("--val-key-degrade", action="store_true",
                        help="also validate on a fixed degraded Key draw (checkpoint selection)")
    parser.add_argument("--val-key-psnr", type=float, default=30.0,
                        help="Key PSNR used by --val-key-degrade (dB)")
    parser.add_argument("--val-key-seed", type=int, default=7,
                        help="seed of the degraded validation draw")
    parser.add_argument("--occlusion", action="store_true", help="feed forward-backward consistency masks to the gate")
    parser.add_argument("--key-variant", default="", help="Key cache suffix, e.g. flow for the learned-flow cache")
    parser.add_argument("--photo-weight", type=float, default=0.5, help="photometric weight for the joint flow (arch v3j)")
    parser.add_argument("--flow-tv-weight", type=float, default=0.01, help="TV(flow) weight for arch v3j")
    parser.add_argument("--rel-weight", type=float, default=0.0, help="BCE weight supervising the per-reference gate with photometric reliability")
    parser.add_argument("--rel-tau", type=float, default=0.08, help="scale of exp(-|warped_ref-clean|/tau)")
    parser.add_argument("--ema-decay", type=float, default=0.0, help="EMA decay; 0 disables (e.g. 0.999)")
    parser.add_argument("--ema-start", type=int, default=1000, help="first step that updates the EMA weights")
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--val-batches", type=int, default=0, help="0 = the whole validation split")
    parser.add_argument("--val-crop-size", type=int, default=0, help="0 = full frame validation; 128 keeps checkpoint selection cheap")
    parser.add_argument("--val-batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-preload", action="store_true")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move(batch: dict, device: torch.device, need_refs: bool) -> dict:
    moved = {
        "noisy": batch["noisy"].to(device, non_blocking=True).float().div_(255.0),
        "clean": batch["clean"].to(device, non_blocking=True).float().div_(255.0),
        "meta": batch["meta"].to(device, non_blocking=True),
    }
    if batch.get("ref_masks") is not None:
        moved["ref_masks"] = batch["ref_masks"].to(device, non_blocking=True)
    if need_refs:
        moved["prior"] = batch["prior"].to(device, non_blocking=True).float().div_(255.0)
        moved["neighbors"] = batch["neighbors"].to(device, non_blocking=True).float().div_(255.0)
        moved["keys"] = (
            batch["keys"].to(device, non_blocking=True).float().div_(255.0)
            if batch["keys"] is not None
            else None
        )
    else:
        moved["prior"] = None
        moved["neighbors"] = None
        moved["keys"] = None
    return moved


def total_variation(flow: torch.Tensor) -> torch.Tensor:
    return (flow[..., :, 1:] - flow[..., :, :-1]).abs().mean() + (
        flow[..., 1:, :] - flow[..., :-1, :]
    ).abs().mean()


def highfreq_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L1 on the 5x5 high-pass residual: the measured link mostly loses HF."""
    pred_hf = prediction - F.avg_pool2d(prediction, 5, 1, 2)
    target_hf = target - F.avg_pool2d(target, 5, 1, 2)
    return (pred_hf - target_hf).abs().mean()


def spectral_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Spectral amplitude L1: restores the frequency balance the link removes."""
    pred = torch.fft.rfft2(prediction.float(), norm="ortho")
    tgt = torch.fft.rfft2(target.float(), norm="ortho")
    return (pred.abs() - tgt.abs()).abs().mean()


def _parse_range(text: str) -> tuple[float, float]:
    low, high = (float(part) for part in text.split(","))
    if high < low:
        raise ValueError(f"empty range {text!r}")
    return low, high


def _uniform(low: float, high: float) -> float:
    return low + (high - low) * random.random()


def degrade_keys(batch: dict, args: argparse.Namespace, device: torch.device,
                 ranges: dict) -> dict:
    """Degradation-aware training: corrupt the GOP Keys like a real side channel.

    Families fire independently with the configured probabilities, then each
    affected sample draws its own severity from the configured range.  This mirrors
    ``evaluate_analog_key_robustness.py`` exactly: the same operators, applied to
    the same pre-aligned Key tensor the model sees at inference.
    """
    keys = batch.get("keys")
    if keys is None or keys.shape[1] == 0:
        return batch
    size = keys.shape[0]
    keys = keys.clone()
    if args.key_occlude_prob > 0:
        mask = torch.rand(size, device=device) < args.key_occlude_prob
        for index in torch.nonzero(mask).flatten().tolist():
            fraction = _uniform(*ranges["occlude"])
            keys[index:index + 1] = occlude(keys[index:index + 1], fraction)
    if args.key_drop_prob > 0:
        mask = torch.rand(size, device=device) < args.key_drop_prob
        for index in torch.nonzero(mask).flatten().tolist():
            fraction = _uniform(*ranges["drop"])
            keys[index:index + 1] = block_drop(keys[index:index + 1], fraction)
    if args.key_noise_prob > 0:
        mask = torch.rand(size, device=device) < args.key_noise_prob
        for index in torch.nonzero(mask).flatten().tolist():
            psnr = _uniform(*ranges["noise"])
            keys[index:index + 1] = noise(keys[index:index + 1], psnr)
    if args.key_quant_prob > 0:
        mask = torch.rand(size, device=device) < args.key_quant_prob
        bits = max(int(round(_uniform(*ranges["quant"]))), 2)
        if mask.any():
            keys[mask] = quantize(keys[mask], bits)
    if args.key_shift_prob > 0:
        mask = torch.rand(size, device=device) < args.key_shift_prob
        for index in torch.nonzero(mask).flatten().tolist():
            dy, dx = random.choice(((0, 1), (0, -1), (1, 0), (-1, 0)))
            keys[index:index + 1] = shift(keys[index:index + 1], dy, dx)
    if args.key_rotate_prob > 0:
        mask = torch.rand(size, device=device) < args.key_rotate_prob
        for index in torch.nonzero(mask).flatten().tolist():
            degrees = _uniform(-0.5, 0.5)
            keys[index:index + 1] = rotate(keys[index:index + 1], degrees)
    batch["keys"] = keys
    return batch


def augment_references(batch: dict, args: argparse.Namespace, device: torch.device) -> None:
    size = batch["noisy"].shape[0]
    noisy = batch["noisy"]
    if args.ref_dropout > 0:
        mask = torch.rand(size, device=device) < args.ref_dropout
        if mask.any():
            expansion = noisy[mask].unsqueeze(1)
            batch["neighbors"][mask] = expansion.expand(-1, batch["neighbors"].shape[1], -1, -1, -1)
            if batch["keys"] is not None:
                batch["keys"][mask] = expansion.expand(-1, batch["keys"].shape[1], -1, -1, -1)
            if batch.get("ref_masks") is not None:
                batch["ref_masks"][mask] = 0
    if args.key_shuffle_prob > 0 and batch["keys"] is not None:
        mask = torch.rand(size, device=device) < args.key_shuffle_prob
        if mask.any():
            permutation = torch.randperm(size, device=device)
            batch["keys"][mask] = batch["keys"][permutation][mask]
    if args.prior_dropout > 0 and batch["prior"] is not None:
        mask = torch.rand(size, device=device) < args.prior_dropout
        if mask.any():
            batch["prior"][mask] = noisy[mask]
    if args.ref_mismatch > 0:
        # Sequence-level mismatch: the whole reference set comes from another
        # sample, so the gate must fall back to the single-frame prior.
        mask = torch.rand(size, device=device) < args.ref_mismatch
        if mask.any():
            permutation = torch.randperm(size, device=device)
            batch["neighbors"][mask] = batch["neighbors"][permutation][mask]
            if batch["keys"] is not None:
                batch["keys"][mask] = batch["keys"][permutation][mask]
            if batch.get("ref_masks") is not None:
                batch["ref_masks"][mask] = batch["ref_masks"][permutation][mask]


@torch.no_grad()
def evaluate(model, loader, device, need_refs: bool, max_batches: int,
             key_psnr: float | None = None, seed: int = 7) -> dict:
    """Validation metrics, optionally with a fixed degraded-Key draw.

    ``key_psnr`` adds a second pass over the same validation batches with Gaussian
    Key noise at that PSNR.  The noise generator is reseeded per batch index so the
    synthetic Key degradation is identical at every evaluation, which keeps the
    checkpoint ranking stable.
    """
    was_training = model.training
    model.eval()
    totals = {"loss": 0.0, "psnr": 0.0, "ssim": 0.0, "ms_ssim_std": 0.0,
              "degraded_loss": 0.0, "degraded_psnr": 0.0,
              "degraded_ssim": 0.0, "degraded_ms_ssim_std": 0.0}
    per_rate: dict[str, list[float]] = {}
    frames = 0
    for index, batch in enumerate(loader):
        if max_batches > 0 and index >= max_batches:
            break
        moved = move(batch, device, need_refs)
        for degraded in ((False, True) if key_psnr is not None and moved["keys"] is not None else (False,)):
            keys = moved["keys"]
            if degraded:
                generator = torch.Generator(device=device)
                generator.manual_seed(seed + index)
                keys = noise(keys, key_psnr, generator)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(
                    moved["noisy"], moved["neighbors"], keys, moved["meta"],
                    prior=moved["prior"], ref_masks=moved.get("ref_masks"),
                )
                losses = restoration_loss(output, moved["clean"], use_uncertainty="uncertainty" in output)
            restored = output["restored"].float()
            mse = (restored - moved["clean"]).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
            psnr = 10.0 * torch.log10(1.0 / mse)
            prefix = "degraded_" if degraded else ""
            totals[f"{prefix}loss"] += float(losses["loss"]) * restored.shape[0]
            totals[f"{prefix}psnr"] += float(psnr.sum())
            totals[f"{prefix}ssim"] += float(ssim_per_sample(restored, moved["clean"]).sum())
            totals[f"{prefix}ms_ssim_std"] += float(ms_ssim_std_per_sample(restored, moved["clean"]).sum())
            if not degraded:
                for value, rate in zip(psnr.cpu().tolist(), batch["rate"]):
                    per_rate.setdefault(str(int(rate)), []).append(float(value))
            frames += 0 if degraded else restored.shape[0]
    model.train(was_training)
    result = {"loss": totals["loss"] / max(frames, 1), "psnr": totals["psnr"] / max(frames, 1),
              "ssim": totals["ssim"] / max(frames, 1),
              "ms_ssim_std": totals["ms_ssim_std"] / max(frames, 1)}
    result["per_rate_psnr"] = {rate: float(np.mean(values)) for rate, values in sorted(per_rate.items())}
    result["frames"] = frames
    if key_psnr is not None:
        result["psnr_key_degraded"] = totals["degraded_psnr"] / max(frames, 1)
        result["ssim_key_degraded"] = totals["degraded_ssim"] / max(frames, 1)
        result["val_key_psnr"] = key_psnr
    return result


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    rates = tuple(int(part) for part in args.rates.split(",") if part.strip())
    need_refs = args.arch in ("v3", "v3j", "burst", "burstk")
    use_keys = args.arch != "burst"
    offsets = tuple(int(part) for part in args.neighbors.split(",") if part.strip()) if need_refs else ()
    if args.key_degrade:
        # Parsed ranges stay outside vars(args) so config.json is JSON-serialisable.
        key_ranges = {
            "noise": _parse_range(args.key_noise_psnr),
            "quant": _parse_range(args.key_quant_bits),
            "drop": _parse_range(args.key_drop_fraction),
            "occlude": _parse_range(args.key_occlude_fraction),
        }
        if not need_refs or not use_keys:
            raise ValueError("--key-degrade needs an architecture that consumes Keys (v3/burstk)")
    else:
        key_ranges = {}

    common = dict(
        rates=rates,
        gop=args.gop,
        cache_root=args.cache_root,
        restored_root=args.restored_root if need_refs else None,
        warped_root=args.warped_root if need_refs else None,
        use_clean_keys=use_keys,
        neighbor_offsets=offsets,
        prealigned=need_refs,
        use_masks=bool(args.occlusion),
        key_variant=args.key_variant,
    )
    if args.dataset == "xiph":
        # The Xiph port has a different (ragged) layout; same protocol, same losses.
        from xiph_data import XiphWindowDataset, xiph_collate

        xiph_common = dict(
            rates=rates,
            gop=args.gop,
            cache_root=args.cache_root,
            restored_root=args.restored_root if need_refs else None,
            warped_root=args.warped_root if need_refs else None,
            neighbor_offsets=offsets,
            fold=args.fold,
        )
        train_set = XiphWindowDataset(
            split="train", train=True, crop_size=args.crop_size,
            preload=not args.no_preload, **xiph_common,
        )
        val_set = XiphWindowDataset(
            split="val", train=False, crop_size=args.val_crop_size,
            preload=False, **xiph_common,
        )
        collate = xiph_collate
        split_text = f"scenes train/val = {len(train_set.split_payload['split']['train'])}" \
                     f"/{len(val_set.split_payload['split']['val'])}"
    else:
        train_set = AnalogWindowDataset(
            split="train", train=True, crop_size=args.crop_size,
            preload=not args.no_preload, **common,
        )
        val_set = AnalogWindowDataset(
            split="val", train=False, crop_size=args.val_crop_size, preload=False,
            shared_arrays=train_set.arrays(), **common,
        )
        collate = analog_collate
        split_text = f"non-key counts {split_counts(args.gop)}"
    print(f"train samples {len(train_set)}  val samples {len(val_set)}  {split_text}", flush=True)

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=0, pin_memory=device.type == "cuda", collate_fn=collate,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.val_batch_size, shuffle=False,
        num_workers=0, pin_memory=device.type == "cuda", collate_fn=collate,
    )

    if args.arch in ("burst", "burstk"):
        model = build_analog_model(
            args.arch, base=args.base, num_neighbors=len(offsets),
            num_keys=2 if args.arch == "burstk" else 0,
        ).to(device)
    elif need_refs:
        model = build_analog_model(
            args.arch, base=args.base, num_neighbors=len(offsets), num_keys=2,
            use_occlusion=bool(args.occlusion),
            joint_flow=args.arch == "v3j",
        ).to(device)
    else:
        model = build_analog_model(args.arch, base=args.base).to(device)
    print(f"{args.arch}: {count_parameters(model)/1e6:.2f} M parameters", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ema_model = None
    if args.ema_decay > 0:
        ema_model = copy.deepcopy(model).eval()
        for parameter in ema_model.parameters():
            parameter.requires_grad_(False)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    start_step = 0
    best_psnr = float("-inf")
    best_ema_psnr = float("-inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
            for group in optimizer.param_groups:
                group["lr"] = args.lr
        start_step = int(checkpoint.get("step", 0))
        best_psnr = float(checkpoint.get("best_val_psnr", float("-inf")))
        print(f"resumed {args.resume} at step {start_step}", flush=True)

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
        moved = move(batch, device, need_refs)
        if need_refs:
            augment_references(moved, args, device)
            if args.key_degrade:
                degrade_keys(moved, args, device, key_ranges)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            output = model(
                moved["noisy"], moved["neighbors"], moved["keys"], moved["meta"],
                prior=moved["prior"], ref_masks=moved.get("ref_masks"),
            )
            losses = restoration_loss(
                output, moved["clean"], use_uncertainty="uncertainty" in output
            )
        if args.hf_weight:
            hf_term = highfreq_loss(output["restored"].float(), moved["clean"].float())
            losses["hf"] = hf_term.detach()
            losses["loss"] = losses["loss"] + args.hf_weight * hf_term
        if args.arch == "v3j" and "warped_references" in output:
            warped_refs = output["warped_references"]
            photo_term = (warped_refs - moved["clean"].unsqueeze(1)).abs().mean()
            flow_tv = sum(total_variation(flow) for flow in output["flows"]) / max(len(output["flows"]), 1)
            losses["photo"] = photo_term.detach()
            losses["flow_tv"] = flow_tv.detach()
            losses["loss"] = losses["loss"] + args.photo_weight * photo_term + args.flow_tv_weight * flow_tv
        if args.rel_weight and "reference_logits" in output:
            references = output.get("warped_references")
            if references is None:
                references = moved["neighbors"]
                if moved["keys"] is not None:
                    references = torch.cat([references, moved["keys"]], dim=1)
            batch_size, num_refs = references.shape[0], references.shape[1]
            height, width = references.shape[-2], references.shape[-1]
            ref_small = F.avg_pool2d(
                references.reshape(-1, 1, height, width), 4
            ).reshape(batch_size, num_refs, 1, height // 4, width // 4)
            clean_small = F.avg_pool2d(moved["clean"], 4).unsqueeze(1)
            target_rel = torch.exp(-(ref_small - clean_small).abs() / args.rel_tau).squeeze(2)
            rel_term = F.binary_cross_entropy_with_logits(
                output["reference_logits"].float(), target_rel.clamp(0.0, 1.0)
            )
            losses["reliability"] = rel_term.detach()
            losses["loss"] = losses["loss"] + args.rel_weight * rel_term
        if args.fft_weight:
            fft_term = spectral_loss(output["restored"], moved["clean"])
            losses["fft"] = fft_term.detach()
            losses["loss"] = losses["loss"] + args.fft_weight * fft_term
        if args.ssim_weight:
            from losses import ssim_loss

            ssim_term = ssim_loss(output["restored"].float(), moved["clean"].float())
            losses["ssim_term"] = ssim_term.detach()
            losses["loss"] = losses["loss"] + args.ssim_weight * ssim_term
        scaler.scale(losses["loss"]).backward()
        scaler.step(optimizer)
        scaler.update()
        if ema_model is not None and step >= args.ema_start:
            decay = args.ema_decay
            with torch.no_grad():
                for ema_parameter, parameter in zip(ema_model.parameters(), model.parameters()):
                    ema_parameter.mul_(decay).add_(parameter.detach(), alpha=1.0 - decay)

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
            if "hf" in losses:
                record["hf"] = float(losses["hf"].cpu())
            if "ssim_term" in losses:
                record["ssim_term"] = float(losses["ssim_term"].cpu())
            for extra in ("photo", "flow_tv", "reliability"):
                if extra in losses:
                    record[extra] = float(losses[extra].cpu())
            if "reference_weights" in output:
                record["reference_weights"] = [
                    round(float(w), 3) for w in output["reference_weights"].mean(dim=0).cpu()
                ]
            if step % args.eval_every == 0 or step == args.steps:
                val_key_psnr = args.val_key_psnr if args.val_key_degrade else None
                record["val"] = evaluate(
                    model, val_loader, device, need_refs, args.val_batches,
                    key_psnr=val_key_psnr, seed=args.val_key_seed,
                )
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
                if ema_model is not None:
                    record["val_ema"] = evaluate(
                        ema_model, val_loader, device, need_refs, args.val_batches,
                        key_psnr=val_key_psnr, seed=args.val_key_seed,
                    )
                    if record["val_ema"]["psnr"] > best_ema_psnr:
                        best_ema_psnr = record["val_ema"]["psnr"]
                        torch.save(
                            {
                                "model": ema_model.state_dict(),
                                "args": vars(args),
                                "best_val_psnr": best_ema_psnr,
                                "step": step,
                                "ema": True,
                            },
                            out_dir / "best_ema.pt",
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
    if not (out_dir / "best.pt").exists():
        torch.save(payload, out_dir / "best.pt")


if __name__ == "__main__":
    main()

















