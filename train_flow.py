r"""Train the small alignment network with clean photometric supervision.

For every frame the network sees (restored target, restored reference) — exactly
what is available at test time — and is supervised by warping the *clean*
reference onto the *clean* target:

    loss = Charbonnier(warp(clean_ref, flow), clean_target) + 0.01 * TV(flow)

Validation reports the warped-reference PSNR per reference type, which is the
quantity the offline Farneback pipeline reaches at 26.54 dB (wireless, restored
neighbour) and 26.5 dB in the v3 cache.

Run:

    & $py .\train_flow.py --condition wireless `
        --cache 'data/array_cache_severe' `
        --restored-cache 'data/array_cache_restored_wireless' `
        --steps 12000 --batch-size 32 --out 'runs/flow_wireless_v1'
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from data import read_jsonl
from flow_models import FlowNet, upsample_flow, warp_with_flow
from losses import ssim_per_sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/metaiot_received_dataset")
    parser.add_argument("--condition", default="wireless")
    parser.add_argument("--cache", default="data/array_cache_severe")
    parser.add_argument("--restored-cache", default="data/array_cache_restored_wireless")
    parser.add_argument("--metadata-dir", default=None)
    parser.add_argument("--neighbors", default="-2,-1,1,2")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--smooth-weight", type=float, default=0.01)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--val-frames", type=int, default=270)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


class FlowPairDataset(Dataset):
    """(restored target, restored reference, clean reference, clean target) pairs."""

    def __init__(
        self,
        data_root: str,
        split: str,
        condition: str,
        cache: str,
        restored_cache: str,
        metadata_dir: str | None,
        offsets: tuple[int, ...],
        train: bool,
    ):
        self.records = [
            record
            for record in read_jsonl(Path(metadata_dir or Path(data_root) / "metadata") / f"{split}.jsonl")
            if record["condition"] == condition and not bool(record["is_key"])
        ]
        self.clean = np.load(Path(cache) / "clean.npy", mmap_mode="r")
        self.restored = np.load(Path(restored_cache) / "restored.npy", mmap_mode="r")
        self.offsets = offsets
        self.train = train

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        sequence = int(record["sequence_id"])
        frame = int(record["frame"])
        frames = self.clean.shape[1]
        keys = (("key", int(record["prev_key_index"])), ("key", int(record["next_key_index"])))
        choices = [("offset", offset) for offset in self.offsets] + list(keys)
        kind, value = random.choice(choices)
        if kind == "offset":
            position = int(min(max(frame + value, 0), frames - 1))
            reference_clean = np.asarray(self.clean[sequence, position])
            reference_restored = np.asarray(self.restored[sequence, position])
        else:
            reference_clean = np.asarray(self.clean[sequence, value])
            reference_restored = reference_clean  # Key frames keep the clean image in the cache
        target_clean = np.asarray(self.clean[sequence, frame])
        target_restored = np.asarray(self.restored[sequence, frame])
        return {
            "target_restored": target_restored,
            "reference_restored": reference_restored,
            "reference_clean": reference_clean,
            "target_clean": target_clean,
            "kind": kind,
        }


def collate(items: list[dict]) -> dict[str, torch.Tensor]:
    tensors = {}
    for key in ("target_restored", "reference_restored", "reference_clean", "target_clean"):
        tensors[key] = torch.from_numpy(np.stack([item[key] for item in items])).float().div_(255.0).unsqueeze(1)
    return tensors


def shared_crop(batch: dict[str, torch.Tensor], crop_size: int) -> dict[str, torch.Tensor]:
    if crop_size <= 0:
        return batch
    height, width = batch["target_clean"].shape[-2:]
    top = random.randint(0, height - crop_size)
    left = random.randint(0, width - crop_size)
    return {
        key: value[..., top : top + crop_size, left : left + crop_size]
        for key, value in batch.items()
    }


def total_variation(flow: torch.Tensor) -> torch.Tensor:
    return (flow[..., :, 1:] - flow[..., :, :-1]).abs().mean() + (flow[..., 1:, :] - flow[..., :-1, :]).abs().mean()


def describe(psnr: np.ndarray, ssim: np.ndarray) -> dict[str, float]:
    return {"psnr": float(psnr.mean()), "ssim": float(ssim.mean())}


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    offsets = tuple(int(part) for part in args.neighbors.split(",") if part.strip())

    train_set = FlowPairDataset(
        args.data_root, "train", args.condition, args.cache, args.restored_cache,
        args.metadata_dir, offsets, train=True,
    )
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=0, collate_fn=collate,
    )
    all_val = [
        record
        for record in read_jsonl(Path(args.metadata_dir or Path(args.data_root) / "metadata") / "test.jsonl")
        if record["condition"] == args.condition and not bool(record["is_key"])
    ]
    stride = max(len(all_val) // max(args.val_frames, 1), 1)
    val_records = all_val[::stride]
    if len(val_records) > args.val_frames:
        # uniform random subsample: a fixed stride lands only on frames that sit
        # right after a Key (f % gop == 1), where prev_key == f-1 and the Key
        # reference equals the previous frame, which biases the per-type numbers.
        val_records = random.Random(0).sample(val_records, args.val_frames)

    model = FlowNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8")
    metrics_path = out_dir / "metrics.jsonl"

    clean = train_set.clean
    restored = train_set.restored
    best = float("-inf")
    started = time.perf_counter()
    iterator = iter(train_loader)
    for step in range(1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        batch = shared_crop(batch, args.crop_size)
        target_restored = batch["target_restored"].to(device)
        reference_restored = batch["reference_restored"].to(device)
        reference_clean = batch["reference_clean"].to(device)
        target_clean = batch["target_clean"].to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            output = model(target_restored, reference_restored)
            flow = upsample_flow(output["flow2"].float(), target_clean.shape[-2:])
            warped = warp_with_flow(reference_clean, flow)
            error = (warped - target_clean).abs()
            photometric = torch.sqrt(error * error + 1e-6).mean()
            loss = photometric + args.smooth_weight * total_variation(output["flow2"].float())
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % 50 == 0 or step == args.steps:
            elapsed = time.perf_counter() - started
            record = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "photometric": float(photometric.detach().cpu()),
                "img_per_sec": step * args.batch_size / max(elapsed, 1e-6),
            }
            if step % args.eval_every == 0 or step == args.steps:
                record["val"] = evaluate(model, val_records, clean, restored, offsets, device)
                if record["val"]["psnr_all"] > best:
                    best = record["val"]["psnr_all"]
                    torch.save({"model": model.state_dict(), "args": vars(args), "step": step,
                                "best_val_psnr": best}, out_dir / "best.pt")
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps(record, ensure_ascii=False), flush=True)
    torch.save({"model": model.state_dict(), "args": vars(args), "step": args.steps,
                "best_val_psnr": best}, out_dir / "last.pt")


@torch.no_grad()
def evaluate(model, records, clean, restored, offsets, device) -> dict[str, float]:
    model.eval()
    frames = clean.shape[1]
    buckets: dict[str, list[tuple[float, float]]] = {}
    for record in records:
        sequence = int(record["sequence_id"])
        frame = int(record["frame"])
        target_clean = torch.from_numpy(np.asarray(clean[sequence, frame])).float().div_(255.0)[None, None].to(device)
        target_restored = torch.from_numpy(np.asarray(restored[sequence, frame])).float().div_(255.0)[None, None].to(device)
        candidates = [("offset%d" % offset, int(min(max(frame + offset, 0), frames - 1)), True) for offset in offsets]
        candidates += [("prevkey", int(record["prev_key_index"]), False), ("nextkey", int(record["next_key_index"]), False)]
        for name, position, is_neighbor in candidates:
            reference_clean = torch.from_numpy(np.asarray(clean[sequence, position])).float().div_(255.0)[None, None].to(device)
            reference_restored = (
                torch.from_numpy(np.asarray(restored[sequence, position])).float().div_(255.0)[None, None].to(device)
                if is_neighbor else reference_clean
            )
            output = model(target_restored, reference_restored)
            flow = upsample_flow(output["flow2"].float(), target_clean.shape[-2:])
            warped = warp_with_flow(reference_clean, flow)
            mse = (warped - target_clean).pow(2).mean().clamp_min(1e-10)
            psnr = float(10.0 * torch.log10(1.0 / mse))
            ssim = float(ssim_per_sample(warped, target_clean))
            buckets.setdefault(name, []).append((psnr, ssim))
    model.train()
    result = {}
    all_psnr = []
    for name, values in sorted(buckets.items()):
        psnr = np.array([value[0] for value in values])
        ssim = np.array([value[1] for value in values])
        result[name] = describe(psnr, ssim)
        all_psnr.extend(psnr.tolist())
    result["psnr_all"] = float(np.mean(all_psnr))
    return result


if __name__ == "__main__":
    main()
