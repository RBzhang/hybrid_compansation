r"""Frozen PRAF inference using the strict K/A loader; predictions stay float32."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from analog_models import build_analog_model
from robust_reference_build import git_commit, require_weights, sha256_file, write_summary
from robust_reference_data import StrictReferenceDataset, collate_strict
from robust_reference_spec import (
    FRAMES,
    HEIGHT,
    PRAF_CHECKPOINT,
    SCENES,
    WIDTH,
    mkdirs,
    praf_pred_path,
)


def load_praf(device: torch.device):
    ckpt = torch.load(PRAF_CHECKPOINT, map_location=device, weights_only=False)
    model = build_analog_model("burstk", base=64, num_neighbors=6, num_keys=2).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def infer(split: str, key: str, gop: int, variants: list[str], batch_size: int = 4,
          local_scenes: list[int] | None = None, force: bool = False) -> None:
    require_weights()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_praf(device)
    n_scenes = len(SCENES[split])
    for variant in variants:
        out = praf_pred_path(split, key, gop, variant)
        if local_scenes is not None:
            out = out.with_name(out.stem + "_smoke.f32.npy")
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() and not force:
            print("skip prediction", out)
            continue
        started = time.perf_counter()
        ds = StrictReferenceDataset(split, key, gop, variant, local_scenes=local_scenes, verify_hashes=False)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_strict)
        shape = (n_scenes, FRAMES, HEIGHT, WIDTH) if local_scenes is None else (len(local_scenes), FRAMES, HEIGHT, WIDTH)
        if local_scenes is not None:
            local_map = {local: i for i, local in enumerate(local_scenes)}
        tmp = out.with_suffix(".tmp.npy")
        array = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=shape)
        if local_scenes is None:
            local_map = {i: i for i in range(n_scenes)}
        with torch.no_grad():
            for batch in loader:
                noisy = batch["noisy"].float().div_(255.0).to(device)
                prior = batch["prior"].float().div_(255.0).to(device)
                neighbors = batch["neighbors"].float().div_(255.0).to(device)
                keys = batch["keys"].float().div_(255.0).to(device)
                meta = batch["meta"].to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16,
                                    enabled=device.type == "cuda"):
                    pred = model(noisy, neighbors, keys, meta, prior=prior)["restored"].float().clamp(0.0, 1.0)
                pred = pred[:, 0].cpu().numpy()
                for i, (gscene, frame, local) in enumerate(zip(batch["sequence_id"], batch["frame"], batch["_local_scene"])):
                    if frame % gop == 0:
                        raise RuntimeError("PRAF target must be A")
                    array[local_map[local], frame] = pred[i]
                if len(ds) and (getattr(infer, "_seen", 0) % 512 == 0):
                    pass
            print(f"inferred {split} {key} L{gop} {variant}: {len(ds)} frames", flush=True)
        array.flush()
        del array
        tmp.replace(out)
        write_summary(out.with_suffix(".json"), {
            "kind": "praf_frozen_prediction_float32", "split": split, "key": key, "L": gop,
            "variant": variant, "local_scenes": local_scenes, "frames_nonzero_A": len(ds),
            "model": str(PRAF_CHECKPOINT), "model_sha256": sha256_file(PRAF_CHECKPOINT),
            "input_prior": ds.prior_path.name, "input_keys": ds.keys_path.name,
            "input_keys_sha256": sha256_file(ds.keys_path),
            "float_storage": "float32 clipped [0,1]", "K_time_values": "0 sentinel, never evaluated",
            "inference_precision": "CUDA autocast float16, output cast float32 (matches prior round)",
            "seconds": round(time.perf_counter() - started, 1), "code_commit": git_commit(),
            "sha256": sha256_file(out),
        })
        print("saved prediction", out, f"{time.perf_counter()-started:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("train", "val", "test"))
    parser.add_argument("--configs", nargs="+", default=["3M_L10"])
    parser.add_argument("--variants", nargs="+", default=["D"], choices=("D", "D1", "R", "B4"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    mkdirs()
    for cfg in args.configs:
        key, ltxt = cfg.split("_L")
        local = [0, 1] if args.smoke else None
        infer(args.split, key, int(ltxt), args.variants, args.batch_size, local, args.force)


if __name__ == "__main__":
    main()
