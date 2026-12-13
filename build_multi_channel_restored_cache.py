r"""First pass for the multi-channel protocol: teacher-only single-frame prior.

For every condition and **every** frame (train/val/test, Key frames included) the
fixed SFP is run on the real received image and the result is cached:

    restored[condition][scene, frame] = SFP(noisy[condition][scene, frame])

This is deliberately teacher-only (§4.2 of the task book): a Key position must
never be pre-filled with ground truth, because under a different ``L`` that
position becomes a simulated target or a neighbour.  The current GOP is applied
at load time by :class:`multi_channel_data.MultiChannelDataset`, which swaps a
neighbour slot that lands on a Key for that Key's aligned digital reference.

The cache is written to ``*.tmp.npy`` and renamed only when every position has
been written and verified, so an interrupted run can never look complete.
``summary.json`` records the checkpoint hash, per-array SHA-256, coverage and an
independent re-inference check (uint8 rounding; any difference is reported).

Run::

    python build_multi_channel_restored_cache.py `
        --checkpoint runs/attenuation_300ksps_20261213/a1_sfp/best_ema.pt `
        --arch nafnet --base 32 --gop 10 `
        --cache-root data/multi_channel_cache --out data/multi_channel_restored
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from multi_channel_spec import (
    ATT_CONDITIONS,
    FRAMES,
    HEIGHT,
    META_DIM,
    WIDTH,
    condition,
    key_indices,
)
from analog_models import build_analog_model, count_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--arch", default="nafnet", choices=("nafnet", "vanilla", "b0"))
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--conditions", default="", help="default = the five att_r300_* conditions")
    parser.add_argument("--cache-root", default="data/multi_channel_cache")
    parser.add_argument("--analog-cache-root", default="data/analog_cache",
                        help="where the historical rate arrays live (U1 only)")
    parser.add_argument("--out", default="data/multi_channel_restored")
    parser.add_argument("--gop", type=int, default=10, help="only affects the metadata vector")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--scenes", type=int, default=270, help="smoke test: first N scenes")
    parser.add_argument("--verify-frames", type=int, default=40,
                        help="frames recomputed one-by-one to check the cache (0 disables)")
    parser.add_argument("--allow-partial", action="store_true",
                        help="smoke test only: allow --scenes < 270 (marks the summary partial)")
    parser.add_argument("--allow-orig", action="store_true",
                        help="also build the historical rate conditions (U1); requires a distinct "
                             "output root, the shipped data/analog_restored is never overwritten")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def meta_vector(rate_ksps: int, frame: int, gop: int) -> list[float]:
    """The 12-D metadata vector of :meth:`MultiChannelDataset._metadata`."""
    prev_key, next_key, next_valid = key_indices(frame, gop)
    rate_norm = rate_ksps / 500.0
    one_hot = [1.0 if rate_ksps == item else 0.0 for item in (100, 200, 300, 400, 500)]
    return [
        1.0,
        float(next_valid),
        (frame - prev_key) / float(gop),
        (next_key - frame) / float(gop) if next_valid else 0.0,
        rate_norm,
        *one_hot,
        float(next_valid == 0),
        gop / 10.0,
    ]


@torch.no_grad()
def infer(model, noisy: np.ndarray, rate_ksps: int, gop: int, device, batch_size: int,
          start_frame: int = 0) -> np.ndarray:
    """Teacher output for ``noisy`` [n, H, W] uint8 -> uint8 [n, H, W].

    ``start_frame`` is the scene frame index of ``noisy[0]``; the metadata vector
    depends on the frame position inside the GOP, so a single-frame call must pass
    the real frame index (a slice starting at 0 would silently use frame 0's meta).
    """
    outputs = []
    for start in range(0, noisy.shape[0], batch_size):
        chunk = noisy[start : start + batch_size]
        tensor = torch.from_numpy(np.array(chunk, copy=True)).float().div_(255.0).unsqueeze(1).to(device)
        frames = range(start_frame + start, start_frame + start + chunk.shape[0])
        meta = torch.tensor(
            [meta_vector(rate_ksps, frame, gop) for frame in frames],
            dtype=torch.float32,
            device=device,
        )
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            prediction = model(tensor, meta=meta)["restored"]
        outputs.append(
            prediction.float().clamp(0.0, 1.0).mul_(255.0).round().byte().cpu().numpy()[:, 0]
        )
    return np.concatenate(outputs, axis=0)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cache_root = Path(args.cache_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    conditions = tuple(part.strip() for part in args.conditions.split(",") if part.strip())
    conditions = conditions or ATT_CONDITIONS
    for cid in conditions:
        spec = condition(cid)
        if spec.family != "att" and not args.allow_orig:
            raise ValueError(
                f"{cid}: the historical rates keep their shipped data/analog_restored cache; "
                "pass --allow-orig with a distinct output root for a ten-condition (U1) rebuild"
            )
        if spec.family == "orig" and out.resolve() == Path("data/analog_restored").resolve():
            raise ValueError("refusing to overwrite the shipped data/analog_restored cache")

    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_analog_model(args.arch, base=args.base).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    checkpoint_sha = sha256_file(checkpoint_path)
    print(f"loaded {checkpoint_path} ({count_parameters(model)/1e6:.2f} M params, "
          f"sha256 {checkpoint_sha[:12]}...)", flush=True)

    clean = np.load(cache_root / "clean.npy", mmap_mode="r")
    scenes = min(args.scenes, clean.shape[0])
    shape = (clean.shape[0], FRAMES, HEIGHT, WIDTH)
    started = time.perf_counter()
    summary: dict = {
        "kind": "multi_channel_restored_cache",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "code_commit": git_commit(),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_step": int(checkpoint.get("step", 0)),
        "checkpoint_selection_metric": checkpoint.get("selection_metric"),
        "arch": args.arch,
        "base": args.base,
        "gop_for_metadata": args.gop,
        "shape": list(shape),
        "scenes_written": scenes,
        "partial": bool(scenes < shape[0]),
        "teacher_only": True,
        "note": "Key positions store the teacher output; the dataset substitutes the "
                "aligned clean Key for the current GOP at load time",
        "conditions": {},
    }
    sources = {}
    for cid in conditions:
        spec = condition(cid)
        noisy_path = cache_root / f"noisy_{spec.cache_stem}.npy"
        if not noisy_path.exists() and spec.family == "orig":
            # the historical rates keep their arrays in data/analog_cache
            noisy_path = Path(args.analog_cache_root) / f"noisy_{spec.cache_stem}.npy"
        sources[cid] = {"noisy": {"path": str(noisy_path), "sha256": sha256_file(noisy_path)}}
        noisy = np.load(noisy_path, mmap_mode="r")
        target = out / f"restored_{spec.cache_stem}.npy"
        if target.exists() and not args.force:
            print(f"skip {target.name} (exists; use --force to rebuild)", flush=True)
            summary["conditions"][cid] = {
                "path": str(target), "sha256": sha256_file(target), "reused": True,
            }
            continue
        temporary = out / f"restored_{spec.cache_stem}.tmp.npy"
        if temporary.exists():
            temporary.unlink()
        restored = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=shape)
        written = np.zeros((shape[0], FRAMES), dtype=bool)
        condition_started = time.perf_counter()
        for scene in range(scenes):
            prediction = infer(model, np.asarray(noisy[scene]), spec.pixel_rate_ksps, args.gop,
                               device, args.batch_size)
            restored[scene] = prediction
            written[scene, :] = True
            if (scene + 1) % 30 == 0 or scene + 1 == scenes:
                print(f"  {cid}: {scene + 1}/{scenes} scenes "
                      f"({time.perf_counter() - condition_started:.0f}s)", flush=True)
        restored.flush()
        del restored
        coverage = int(written.sum())
        if scenes < shape[0]:
            coverage_ok = bool(args.allow_partial)
        else:
            coverage_ok = coverage == shape[0] * FRAMES
        if not coverage_ok:
            raise SystemExit(
                f"{cid}: coverage {coverage}/{shape[0] * FRAMES} -- refusing to publish a "
                "partial teacher cache (use --allow-partial only for smoke tests)"
            )

        # independent re-inference of a deterministic sample, one frame per batch
        verify: dict = {"frames": 0, "max_abs_diff": 0, "over_one_lsb": 0}
        if args.verify_frames:
            check = np.load(temporary, mmap_mode="r")
            # sample only inside the scenes actually written (a partial smoke run
            # leaves the rest of the memmap uninitialised)
            picks = np.linspace(0, scenes * FRAMES - 1, min(args.verify_frames, scenes * FRAMES))
            picks = np.unique(picks.astype(int))
            worst = 0
            over = 0
            for flat in picks:
                scene, frame = divmod(int(flat), FRAMES)
                single = infer(model, np.asarray(noisy[scene, frame : frame + 1]),
                               spec.pixel_rate_ksps, args.gop, device, 1, start_frame=frame)
                diff = int(np.abs(single[0].astype(int) - check[scene, frame].astype(int)).max())
                worst = max(worst, diff)
                over += int(diff > 1)
            verify = {"frames": len(picks), "max_abs_diff": worst, "over_one_lsb": over}
            del check
            print(f"  {cid}: verification {verify}", flush=True)
        target.unlink(missing_ok=True)
        temporary.replace(target)
        summary["conditions"][cid] = {
            "path": str(target),
            "sha256": sha256_file(target),
            "bytes": target.stat().st_size,
            "reused": False,
            "coverage": f"{coverage}/{shape[0] * FRAMES}",
            "verify": verify,
            "seconds": round(time.perf_counter() - condition_started, 1),
            "sources": sources[cid],
        }
        print(f"wrote {target} ({summary['conditions'][cid]['seconds']}s)", flush=True)

    # merge with an existing summary so incremental --conditions runs accumulate
    previous = out / "summary.json"
    if previous.exists():
        try:
            prior = json.loads(previous.read_text(encoding="utf-8"))
            for key, value in prior.get("conditions", {}).items():
                summary["conditions"].setdefault(key, value)
        except Exception:  # noqa: BLE001
            pass
    summary["seconds"] = round(time.perf_counter() - started, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out": str(out), "conditions": sorted(summary["conditions"]),
                      "seconds": summary["seconds"]}, indent=2))


if __name__ == "__main__":
    main()

