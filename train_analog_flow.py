r"""Train a small learned flow for "restored target -> clean Key" alignment.

The offline Farneback flow is estimated on the *restored* target; this script
trains ``FlowNet`` (``flow_models.py``) on the same input pair, but supervises
it with the clean target:

    input:    restored target  +  clean Key
    warp:     clean Key  ->  target coordinates
    loss:     Charbonnier(warped Key, clean target) + TV(flow)
    metric:   PSNR(warped Key, clean target)

Training on the train scenes, validating on the val scenes, then the checkpoint
is used by ``build_analog_warped_cache.py --flow-model`` to rebuild the Key cache.

    conda run -n kun python train_analog_flow.py `
        --cache-root data\analog_cache --restored-root data\analog_restored `
        --gop 10 --steps 12000 --crop-size 128 --out runs\analog_flow_gop10_v1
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

from analog_data import FRAMES, SPLITS, key_indices
from flow_models import FlowNet, upsample_flow, warp_with_flow

RATES = (100, 200, 300, 400, 500)


class FlowPairDataset(Dataset):
    def __init__(
        self,
        split: str,
        rates=RATES,
        gop: int = 10,
        crop_size: int = 128,
        cache_root: str | Path = "data/analog_cache",
        restored_root: str | Path = "data/analog_restored",
        train: bool | None = None,
    ):
        self.split = split
        self.rates = tuple(rates)
        self.gop = gop
        self.crop_size = crop_size
        self.train = (split == "train") if train is None else train
        cache_root = Path(cache_root)
        restored_root = Path(restored_root)
        self.clean = np.load(cache_root / "clean.npy", mmap_mode="r")
        self.noisy = {rate: np.load(cache_root / f"noisy_{rate}.npy", mmap_mode="r") for rate in self.rates}
        self.restored = {rate: np.load(restored_root / f"restored_{rate}.npy", mmap_mode="r") for rate in self.rates}
        self.records = [
            (scene, rate, frame)
            for scene in SPLITS[split]
            for rate in self.rates
            for frame in range(FRAMES)
            if frame % gop != 0
        ]

    def __len__(self):
        return len(self.records)

    def _frame(self, array, scene, frame):
        frame = int(min(max(frame, 0), FRAMES - 1))
        return torch.from_numpy(np.array(array[scene, frame])).unsqueeze(0)

    def __getitem__(self, index):
        scene_name, rate, frame = self.records[index]
        scene = int(scene_name)
        target = self._frame(self.restored[rate], scene, frame)  # blurred, test-time input
        gt = self._frame(self.clean, scene, frame)
        prev_key, next_key, _ = key_indices(frame, self.gop)
        key_index = random.choice((prev_key, next_key)) if self.train else prev_key
        reference = self._frame(self.clean, scene, key_index)
        if self.crop_size > 0:
            top = random.randint(0, 240 - self.crop_size) if self.train else (240 - self.crop_size) // 2
            left = random.randint(0, 320 - self.crop_size) if self.train else (320 - self.crop_size) // 2
            target = target[..., top : top + self.crop_size, left : left + self.crop_size]
            gt = gt[..., top : top + self.crop_size, left : left + self.crop_size]
            reference = reference[..., top : top + self.crop_size, left : left + self.crop_size]
            if self.train and random.random() < 0.5:
                target, gt, reference = (torch.flip(t, dims=[-1]) for t in (target, gt, reference))
        return {
            "target": target,
            "reference": reference,
            "gt": gt,
            "rate": rate,
            "frame": frame,
        }


def collate(batch):
    return {
        "target": torch.stack([item["target"] for item in batch]),
        "reference": torch.stack([item["reference"] for item in batch]),
        "gt": torch.stack([item["gt"] for item in batch]),
        "rate": [item["rate"] for item in batch],
    }


def charbonnier(prediction: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.sqrt((prediction - target).pow(2) + eps * eps).mean()


def total_variation(flow: torch.Tensor) -> torch.Tensor:
    return (flow[..., :, 1:] - flow[..., :, :-1]).abs().mean() + (
        flow[..., 1:, :] - flow[..., :-1, :]
    ).abs().mean()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_psnr = 0.0
    total = 0
    per_rate: dict[int, list[float]] = {}
    for batch in loader:
        target = batch["target"].to(device).float().div_(255.0)
        reference = batch["reference"].to(device).float().div_(255.0)
        gt = batch["gt"].to(device).float().div_(255.0)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            flow = upsample_flow(model(target, reference)["flow2"], gt.shape[-2:])
            warped = warp_with_flow(reference, flow)
        mse = (warped.float() - gt).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
        psnr = 10.0 * torch.log10(1.0 / mse)
        total_psnr += float(psnr.sum())
        total += psnr.numel()
        for value, rate in zip(psnr.cpu().tolist(), batch["rate"]):
            per_rate.setdefault(int(rate), []).append(value)
    model.train()
    return {
        "psnr": total_psnr / max(total, 1),
        "per_rate": {str(rate): float(np.mean(values)) for rate, values in sorted(per_rate.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--restored-root", default="data/analog_restored")
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--gop", type=int, default=10)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--base", type=int, default=24)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--tv-weight", type=float, default=0.01)
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--val-batches", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rates = tuple(int(part) for part in args.rates.split(",") if part.strip())

    train_set = FlowPairDataset(
        "train", rates=rates, gop=args.gop, crop_size=args.crop_size,
        cache_root=args.cache_root, restored_root=args.restored_root,
    )
    val_set = FlowPairDataset(
        "val", rates=rates, gop=args.gop, crop_size=0,
        cache_root=args.cache_root, restored_root=args.restored_root,
    )
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=collate)
    val_loader = DataLoader(val_set, batch_size=8, shuffle=False, collate_fn=collate)
    print(f"train pairs {len(train_set)}  val pairs {len(val_set)}", flush=True)

    model = FlowNet(base=args.base).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    metrics_path = out_dir / "metrics.jsonl"
    best = -float("inf")
    iterator = iter(train_loader)
    model.train()
    last_time = time.perf_counter()
    last_step = 0
    for step in range(1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        target = batch["target"].to(device).float().div_(255.0)
        reference = batch["reference"].to(device).float().div_(255.0)
        gt = batch["gt"].to(device).float().div_(255.0)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            flow2 = model(target, reference)["flow2"]
            flow = upsample_flow(flow2, gt.shape[-2:])
            warped = warp_with_flow(reference, flow)
        photo = charbonnier(warped.float(), gt)
        smooth = total_variation(flow2.float())
        loss = photo + args.tv_weight * smooth
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % 50 == 0 or step == args.steps:
            now = time.perf_counter()
            record = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "photo": float(photo.detach().cpu()),
                "tv": float(smooth.detach().cpu()),
                "img_per_sec": (step - last_step) * args.batch_size / max(now - last_time, 1e-6),
            }
            last_time, last_step = now, step
            if step % args.eval_every == 0 or step == args.steps:
                record["val"] = evaluate(model, val_loader, device)
                if record["val"]["psnr"] > best:
                    best = record["val"]["psnr"]
                    torch.save({"model": model.state_dict(), "args": vars(args), "best_val_psnr": best, "step": step}, out_dir / "best.pt")
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps(record, ensure_ascii=False), flush=True)
    torch.save({"model": model.state_dict(), "args": vars(args), "best_val_psnr": best, "step": args.steps}, out_dir / "last.pt")
    if not (out_dir / "best.pt").exists():
        torch.save({"model": model.state_dict(), "args": vars(args), "best_val_psnr": best, "step": args.steps}, out_dir / "best.pt")


if __name__ == "__main__":
    main()
