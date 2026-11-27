from __future__ import annotations

import json
import random
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


CONDITION_ORDER = ["0dB", "-10dB", "-20dB", "-40dB", "-50dB", "-60dB", "-70dB", "wireless"]
CONDITION_TO_ID = {name: index for index, name in enumerate(CONDITION_ORDER)}


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _read_gray_uncached(path_string: str) -> torch.Tensor:
    path = Path(path_string)
    with Image.open(path) as image:
        image = image.convert("L")
        array = np.asarray(image, dtype=np.uint8).copy()
    return torch.from_numpy(array).float().div_(255.0).unsqueeze(0)


@lru_cache(maxsize=1024)
def read_gray_cached(path_string: str) -> torch.Tensor:
    return _read_gray_uncached(path_string)


def read_gray(path: Path, cache_size: int = 1024) -> torch.Tensor:
    if cache_size <= 0:
        return _read_gray_uncached(str(path))
    return read_gray_cached(str(path))


def shared_crop(
    images: list[torch.Tensor],
    crop_size: int,
    train: bool,
) -> list[torch.Tensor]:
    """Crop all inputs with the same spatial window.

    ``crop_size <= 0`` means "no crop": the full frame is returned, which is
    required for full-frame (320x180) evaluation.
    """
    _, height, width = images[0].shape
    if any(image.shape != images[0].shape for image in images):
        raise ValueError(f"Input images do not have the same shape: {[tuple(x.shape) for x in images]}")

    if crop_size <= 0:
        size_h, size_w = height, width
    elif crop_size > height or crop_size > width:
        raise ValueError(f"crop_size={crop_size} is invalid for {(height, width)}")
    else:
        size_h, size_w = crop_size, crop_size

    top = random.randint(0, height - size_h) if train else (height - size_h) // 2
    left = random.randint(0, width - size_w) if train else (width - size_w) // 2
    result = [image[:, top : top + size_h, left : left + size_w] for image in images]
    if train and random.random() < 0.5:
        result = [torch.flip(image, dims=[2]) for image in result]
    return result


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class MetaIoTFrameDataset(Dataset):
    """Dataset for clean targets and condition-specific received keyframes.

    The manifest stores relative paths under the unified dataset root. The
    loader intentionally uses the same random crop for noisy/current/keyframes
    and target so the temporal correspondence is preserved.
    """

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        crop_size: int = 128,
        train: bool | None = None,
        conditions: Iterable[str] | None = None,
        compute_key_diffs: bool = True,
        load_keys: bool = True,
        cache_size: int = 1024,
        array_cache_root: str | Path | None = None,
        key_source: str = "noisy",
        non_key_only: bool = False,
        metadata_dir: str | Path | None = None,
        preload_arrays: bool = False,
    ):
        self.data_root = Path(data_root)
        self.split = split
        self.crop_size = crop_size
        self.train = split == "train" if train is None else train
        self.compute_key_diffs = compute_key_diffs
        self.load_keys = load_keys
        self.cache_size = cache_size
        self.array_cache_root = Path(array_cache_root) if array_cache_root else None
        if key_source not in {"noisy", "clean"}:
            raise ValueError(f"key_source must be noisy or clean, got {key_source!r}")
        self.key_source = key_source
        self.non_key_only = non_key_only
        self.preload_arrays = preload_arrays
        self._array_cache: dict[str, np.ndarray] = {}
        # `metadata_dir` allows evaluating an alternative manifest view (for
        # example the corrected tail-key manifest) while image paths keep
        # resolving against `data_root`.
        self.metadata_dir = Path(metadata_dir) if metadata_dir else self.data_root / "metadata"
        records = read_jsonl(self.metadata_dir / f"{split}.jsonl")
        allowed = set(conditions) if conditions is not None else None
        self.records = [
            record
            for record in records
            if (allowed is None or record.get("condition") in allowed)
            and (not non_key_only or not bool(record.get("is_key", False)))
        ]
        if not self.records:
            raise ValueError(f"No records found for split={split}, conditions={conditions}")

    def __len__(self) -> int:
        return len(self.records)

    def _path(self, relative: str) -> Path:
        path = self.data_root / relative.replace("\\", "/")
        if not path.exists():
            raise FileNotFoundError(path)
        return path

    def _array(self, kind: str, condition: str | None = None) -> np.ndarray:
        key = f"{kind}:{condition or 'clean'}"
        if key not in self._array_cache:
            if self.array_cache_root is None:
                raise RuntimeError("Array cache is not configured")
            if kind == "clean":
                path = self.array_cache_root / "clean.npy"
            else:
                if condition is None:
                    raise ValueError("condition is required for noisy array cache")
                path = self.array_cache_root / "noisy" / f"{condition}.npy"
            self._array_cache[key] = np.load(path, mmap_mode="r")
        array = self._array_cache[key]
        if self.preload_arrays and array.base is not None:
            # Pull the whole memmap into RAM once: on this machine random access
            # to the memmap files is the training bottleneck, and each cache
            # holds only two arrays (clean + one condition).
            array = np.asarray(array)
            self._array_cache[key] = array
        return array

    def _read_record_image(
        self,
        record: dict[str, Any],
        path_key: str,
        kind: str,
        sequence: int,
        frame: int,
    ) -> torch.Tensor:
        if self.array_cache_root is not None:
            condition = str(record["condition"]) if kind == "noisy" else None
            array = self._array(kind, condition)[sequence, frame]
            return torch.from_numpy(np.asarray(array).copy()).float().div_(255.0).unsqueeze(0)
        return read_gray(self._path(record[path_key]), self.cache_size)

    def _read_key_image(
        self,
        record: dict[str, Any],
        key_index: int,
        noisy_path_key: str,
    ) -> torch.Tensor:
        """Read a reference Key from the selected source domain.

        ``key_source=clean`` uses the clean frame at the Key index. This is
        derived from the manifest's sequence and frame indices because the
        legacy MetaIoT manifest only stores degraded Key paths.
        """
        if self.key_source == "noisy":
            return self._read_record_image(
                record,
                noisy_path_key,
                "noisy",
                int(record["sequence_id"]),
                key_index,
            )
        if self.array_cache_root is not None:
            array = self._array("clean", None)[int(record["sequence_id"]), key_index]
            return torch.from_numpy(np.asarray(array).copy()).float().div_(255.0).unsqueeze(0)
        sequence = str(record["sequence"])
        clean_path = self._path(f"clean/{sequence}/{key_index:08d}.png")
        return read_gray(clean_path, self.cache_size)

    def _metadata(
        self,
        record: dict[str, Any],
        noisy: torch.Tensor,
        prev_key: torch.Tensor,
        next_key: torch.Tensor,
    ) -> torch.Tensor:
        condition = str(record.get("condition", "wireless"))
        snr_known = float(condition != "wireless" and record.get("snr_db") is not None)
        snr_db = _safe_float(record.get("snr_db"), 0.0)
        diff_prev = _safe_float(record.get("diff_prev"), 0.0)
        diff_next = _safe_float(record.get("diff_next"), 0.0)
        if self.compute_key_diffs:
            diff_prev = float(torch.mean(torch.abs(noisy - prev_key)).item())
            diff_next = float(torch.mean(torch.abs(noisy - next_key)).item())
        return torch.tensor(
            [
                float(record.get("is_key", False)),
                float(record.get("prev_key_valid", 1)),
                float(record.get("next_key_valid", 1)),
                _safe_float(record.get("relative_time"), 0.0),
                min(max(_safe_float(record.get("gop"), 10.0) / 40.0, 0.0), 1.0),
                max(min(snr_db / 70.0, 1.0), -1.0),
                snr_known,
                CONDITION_TO_ID.get(condition, 0) / max(len(CONDITION_ORDER) - 1, 1),
                diff_prev,
                diff_next,
            ],
            dtype=torch.float32,
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        sequence = int(record["sequence_id"])
        frame = int(record["frame"])
        noisy = self._read_record_image(record, "noisy_path", "noisy", sequence, frame)
        clean = self._read_record_image(record, "clean_path", "clean", sequence, frame)
        if self.load_keys:
            prev_key = self._read_key_image(
                record, int(record["prev_key_index"]), "prev_key_path"
            )
            next_key = self._read_key_image(
                record, int(record["next_key_index"]), "next_key_path"
            )
        else:
            # B0 never consumes keyframes. Reuse the current tensor as a
            # shape-compatible placeholder and avoid two disk reads/sample.
            prev_key = noisy
            next_key = noisy
        noisy, clean, prev_key, next_key = shared_crop(
            [noisy, clean, prev_key, next_key],
            crop_size=self.crop_size,
            train=self.train,
        )
        # Compute optional key-difference metadata on the crop, not the full
        # 320x180 image. This preserves the feature while reducing CPU work.
        metadata = self._metadata(record, noisy, prev_key, next_key)
        return {
            "noisy": noisy,
            "clean": clean,
            "prev_key": prev_key,
            "next_key": next_key,
            "meta": metadata,
            "sequence": str(record["sequence"]),
            "sequence_id": int(record["sequence_id"]),
            "frame": int(record["frame"]),
            "condition": str(record["condition"]),
            "is_key": bool(record.get("is_key", False)),
        }


def collate_records(batch: list[dict[str, Any]]) -> dict[str, Any]:
    tensor_keys = ("noisy", "clean", "prev_key", "next_key", "meta")
    result: dict[str, Any] = {
        key: torch.stack([item[key] for item in batch], dim=0)
        for key in tensor_keys
    }
    for key in ("sequence", "sequence_id", "frame", "condition", "is_key"):
        result[key] = [item[key] for item in batch]
    return result


def add_batch_key_diffs(batch: dict[str, Any]) -> None:
    """Compute optional key-difference metadata on the active device."""
    meta = batch["meta"].clone()
    meta[:, 8] = (batch["noisy"] - batch["prev_key"]).abs().mean(dim=(1, 2, 3))
    meta[:, 9] = (batch["noisy"] - batch["next_key"]).abs().mean(dim=(1, 2, 3))
    batch["meta"] = meta
