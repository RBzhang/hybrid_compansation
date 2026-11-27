r"""Fast CPU self-test for the data/loss/model plumbing.

Run before a long training or evaluation job:

    & $py .\selftest.py
    & $py .\selftest.py --data-root data/metaiot_received_dataset

Checks are intentionally cheap and deterministic; they guard the invariants
that the 2026-11-25 protocol work depends on.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from data import MetaIoTFrameDataset, collate_records, shared_crop
from losses import ms_ssim_std_per_sample, ssim_per_sample
from models import build_model


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"ok   {message}")


def test_crop() -> None:
    images = [torch.rand(1, 180, 320) for _ in range(4)]
    full = shared_crop(images, crop_size=0, train=False)
    check(all(image.shape == (1, 180, 320) for image in full), "crop_size=0 returns the full frame")
    cropped = shared_crop(images, crop_size=128, train=False)
    check(all(image.shape == (1, 128, 128) for image in cropped), "crop_size=128 returns the centre crop")
    try:
        shared_crop(images, crop_size=400, train=False)
    except ValueError:
        print("ok   oversized crop_size is rejected")
    else:
        raise AssertionError("oversized crop_size must raise")


def test_metrics() -> None:
    torch.manual_seed(0)
    x = torch.rand(2, 1, 128, 128)
    identical = ms_ssim_std_per_sample(x, x)
    check(torch.allclose(identical, torch.ones_like(identical), atol=1e-5), "MS-SSIM(std) of identical images is 1")
    check(float(ssim_per_sample(x, x).min()) > 0.999, "SSIM of identical images is 1")
    noisy = (x + 0.2 * torch.randn_like(x)).clamp(0, 1)
    scores = [float(ms_ssim_std_per_sample(x, (x + s * torch.randn_like(x)).clamp(0, 1)).mean()) for s in (0.01, 0.1, 0.3)]
    check(scores[0] > scores[1] > scores[2], f"MS-SSIM(std) decreases with noise {['%.4f' % s for s in scores]}")
    full_frame = torch.rand(1, 1, 180, 320)
    value = float(ms_ssim_std_per_sample(full_frame, full_frame).item())
    check(math.isclose(value, 1.0, abs_tol=1e-5), "MS-SSIM(std) on a full 320x180 frame is 1")


def test_models() -> None:
    noisy = torch.rand(2, 1, 128, 128)
    keys = torch.rand(2, 1, 128, 128)
    meta = torch.rand(2, 10)
    for name in ("b0", "warp"):
        model = build_model(name).eval()
        with torch.no_grad():
            output = model(noisy, keys, keys, meta)
        check(output["restored"].shape == (2, 1, 128, 128), f"{name} forward output shape")
        check(0.0 <= float(output["restored"].min()) and float(output["restored"].max()) <= 1.0, f"{name} output is clamped to [0,1]")
    model = build_model("nafnet").eval()
    with torch.no_grad():
        output = model(noisy, keys, keys, meta)
    check(output["restored"].shape == (2, 1, 128, 128), "nafnet forward output shape")


def test_manifest(metadata_dir: Path) -> None:
    if not (metadata_dir / "test.jsonl").exists():
        print(f"skip manifest checks: {metadata_dir} not found")
        return
    records = [
        json.loads(line)
        for line in (metadata_dir / "test.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sample = records[:20000]
    non_key = [record for record in sample if not record["is_key"]]
    check(
        all(record["next_key_index"] != record["frame"] for record in non_key),
        "no non-key frame uses itself as its future Key",
    )
    check(
        all(record["next_key_index"] % record["gop"] == 0 and record["prev_key_index"] % record["gop"] == 0 for record in sample),
        "all Key indices lie on the GOP grid",
    )
    invalid = [record for record in non_key if int(record.get("next_key_valid", 1)) == 0]
    check(
        all(record["next_key_index"] == record["prev_key_index"] for record in invalid),
        "frames without a future Key fall back to the previous Key",
    )
    check(bool(invalid), "the tail frames are marked with next_key_valid=0")


def test_dataset(data_root: Path, metadata_dir: Path | None) -> None:
    if not (data_root / "metadata" / "test.jsonl").exists():
        print(f"skip dataset checks: {data_root} not found")
        return
    dataset = MetaIoTFrameDataset(
        data_root,
        split="test",
        crop_size=0,
        train=False,
        conditions=["-70dB"],
        compute_key_diffs=False,
        load_keys=True,
        key_source="clean",
        non_key_only=True,
        metadata_dir=metadata_dir,
    )
    sample = dataset[0]
    check(sample["noisy"].shape == (1, 180, 320), "full-frame dataset sample shape")
    batch = collate_records([dataset[0], dataset[1]])
    check(batch["meta"].shape == (2, 10), "collated metadata shape")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/metaiot_received_dataset")
    parser.add_argument("--metadata-dir", default=None)
    args = parser.parse_args()
    data_root = Path(args.data_root)
    metadata_dir = Path(args.metadata_dir) if args.metadata_dir else data_root / "metadata"
    test_crop()
    test_metrics()
    test_models()
    test_manifest(metadata_dir)
    test_dataset(data_root, Path(args.metadata_dir) if args.metadata_dir else None)
    print("all self-tests passed")


if __name__ == "__main__":
    main()
