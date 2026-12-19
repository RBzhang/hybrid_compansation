r"""Input-mask-first loader and real receiver metadata for robust-reference work."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from multi_channel_spec import build_metadata
from robust_reference_spec import (
    ANALOG_CONDITION,
    ANALOG_NOISY,
    CLEAN,
    CONDITIONS,
    DATA,
    FRAMES,
    OFFSETS,
    RAW_DIGITAL,
    RUN,
    SCENES,
    SFP_META_GOP,
    condition_of,
    key_indices,
    keys_path,
    neighbors_path,
    praf_pred_path,
    prior_path,
    schedule,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def load_verified(path: Path, summary_path: Path | None = None) -> np.ndarray:
    """Open a cache only when its summary hash and identity check out."""
    summary_path = summary_path or path.with_suffix(".json")
    if not path.exists():
        raise FileNotFoundError(path)
    if not summary_path.exists():
        raise FileNotFoundError(f"missing cache provenance: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    recorded = summary.get("sha256")
    if not recorded:
        raise ValueError(f"cache summary has no sha256: {summary_path}")
    actual = sha256_file(path)
    if actual != recorded:
        raise ValueError(f"cache SHA mismatch for {path}: {actual} != {recorded}")
    return np.load(path, mmap_mode="r")


class StrictReferenceDataset(Dataset):
    """PRAF targets are A only. Every hidden modality is masked at load time.

    At a target A frame, the noisy observation and flow target prior come from
    the measured analog side. Neighbour slots whose time is K are filled from
    the selected digital-key variant, never from an analog prior at K.
    """

    def __init__(self, split: str, key: str, gop: int, variant: str,
                 local_scenes: list[int] | None = None, verify_hashes: bool = False):
        if split not in SCENES:
            raise ValueError(split)
        if variant not in {"D", "D1", "R", "B4"}:
            raise ValueError(variant)
        self.split, self.key, self.gop, self.variant = split, key, int(gop), variant
        self.cond = condition_of(key)
        self.prior_path = prior_path(split)
        self.neighbors_path = neighbors_path(split)
        self.keys_path = keys_path(split, key, gop, variant)
        prior = load_verified(self.prior_path) if verify_hashes else np.load(self.prior_path, mmap_mode="r")
        base = load_verified(self.neighbors_path) if verify_hashes else np.load(self.neighbors_path, mmap_mode="r")
        keys = load_verified(self.keys_path) if verify_hashes else np.load(self.keys_path, mmap_mode="r")
        n = len(SCENES[split])
        expected = (n, FRAMES, 240, 320)
        if prior.shape != expected or base.shape != (n, FRAMES, len(OFFSETS), 240, 320) or \
                keys.shape != (n, FRAMES, 2, 240, 320):
            raise ValueError("strict cache shape mismatch")
        if prior.dtype != np.uint8 or base.dtype != np.uint8 or keys.dtype != np.uint8:
            raise ValueError("strict caches must be uint8")
        self.prior, self.base_neighbors, self.keys = prior, base, keys
        self.clean = np.load(CLEAN, mmap_mode="r")
        self.noisy = np.load(ANALOG_NOISY, mmap_mode="r")
        self.local_scenes = list(range(n)) if local_scenes is None else list(local_scenes)
        for local in self.local_scenes:
            if not 0 <= local < n:
                raise IndexError(local)
        self.records: list[tuple[int, int, int]] = []
        for local in self.local_scenes:
            for frame in range(FRAMES):
                if schedule(frame, gop) == "A":
                    self.records.append((local, int(SCENES[split][local]), frame))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        local, scene, frame = self.records[index]
        if schedule(frame, self.gop) != "A":
            raise RuntimeError("strict loader attempted to read a K-time analog target")
        # Explicit first-layer schedule mask. The prior is never read at K.
        if frame % self.gop == 0 or (frame % 20 == 0):
            raise RuntimeError("prior access mask violated")
        noisy = torch.from_numpy(np.array(self.noisy[scene, frame])).unsqueeze(0)
        clean = torch.from_numpy(np.array(self.clean[scene, frame])).unsqueeze(0)
        prior = torch.from_numpy(np.array(self.prior[local, frame])).unsqueeze(0)
        neighbors = torch.from_numpy(np.array(self.base_neighbors[local, frame])).unsqueeze(1)
        keys = torch.from_numpy(np.array(self.keys[local, frame])).unsqueeze(1)
        prev_key, next_key, _ = key_indices(frame, self.gop)
        key_slots = {prev_key: 0, next_key: 1}
        availability = [1] * len(OFFSETS)  # target A: noisy+prior are legal
        ref_sources = []
        for slot, offset in enumerate(OFFSETS):
            position = int(min(max(frame + offset, 0), FRAMES - 1))
            if schedule(position, self.gop) == "K":
                if position not in key_slots:
                    raise RuntimeError(f"neighbour K {position} is not prev/next key for A {frame}")
                neighbors[slot] = keys[key_slots[position]]
                ref_sources.append("K_key_variant")
            else:
                # Unmodified legal-A base warp; sentinel values at some positions
                # can legitimately be all zero after saturation, so mask is by time.
                if position % 20 == 0:
                    raise RuntimeError("neighbour read a globally forbidden prior slot")
                ref_sources.append("A_prior_base_warp")
        return {
            "noisy": noisy, "clean": clean, "prior": prior,
            "neighbors": neighbors, "keys": keys,
            "meta": torch.tensor(build_metadata(ANALOG_CONDITION, frame, self.gop), dtype=torch.float32),
            "sfp_meta": torch.tensor(build_metadata(ANALOG_CONDITION, frame, SFP_META_GOP), dtype=torch.float32),
            "scene": f"{scene:03d}", "sequence_id": scene, "frame": frame,
            "rate": 300, "condition": ANALOG_CONDITION, "condition_id": ANALOG_CONDITION,
            "attenuation_db": 90,
            # Extra metadata is intentionally not consumed by collate/model.
            "_availability": availability, "_ref_sources": ref_sources,
            "_local_scene": local,
        }


def collate_strict(batch: list[dict]) -> dict:
    """Stack tensors; identities/availability stay Python metadata for auditing."""
    result = {
        "noisy": torch.stack([item["noisy"] for item in batch]),
        "clean": torch.stack([item["clean"] for item in batch]),
        "prior": torch.stack([item["prior"] for item in batch]),
        "neighbors": torch.stack([item["neighbors"] for item in batch]),
        "keys": torch.stack([item["keys"] for item in batch]),
        "meta": torch.stack([item["meta"] for item in batch]),
        "sfp_meta": torch.stack([item["sfp_meta"] for item in batch]),
    }
    for key in ("scene", "sequence_id", "frame", "rate", "condition", "condition_id", "attenuation_db",
                "_availability", "_ref_sources", "_local_scene"):
        result[key] = [item[key] for item in batch]
    return result


@lru_cache(maxsize=4096)
def _json_fields(path_text: str) -> dict:
    j = json.loads(Path(path_text).read_text(encoding="utf-8"))
    rows = j["row_sync_ok"]
    pred = j.get("predicted_rows", [])
    row_corr = np.asarray(j.get("row_correlations", []), dtype=np.float64)
    half = np.asarray(j.get("row_half_level_distances", []), dtype=np.float64)
    return {
        "frame_correlation": float(j["frame_correlation"]),
        "row_sync_false_n": int(sum(not x for x in rows)),
        "predicted_rows_n": int(len(pred)),
        "filled_rows": int(j.get("filled_rows", 0)),
        "filled_pixels": int(j.get("filled_pixels", 0)),
        "bit_rate_hz": int(j["bit_rate"]),
        "clock_error_ppm": float(j.get("clock_error_ppm", "nan")),
        "row_corr_mean": float(np.mean(row_corr)) if row_corr.size else float("nan"),
        "row_corr_std": float(np.std(row_corr)) if row_corr.size else float("nan"),
        "row_corr_min": float(np.min(row_corr)) if row_corr.size else float("nan"),
        "row_half_distance_mean": float(np.mean(half)) if half.size else float("nan"),
        "row_sync_len": int(len(rows)),
    }


def receiver_fields(key: str, scene: int, frame: int) -> dict:
    cond = condition_of(key)
    path = cond.raw_dir() / f"{scene:03d}" / f"{frame:08d}.json"
    out = dict(_json_fields(str(path)))
    out.update({"condition": cond.condition, "rate_mbps": cond.rate_mbps,
                "attenuation_db": cond.attenuation_db, "scene": f"{scene:03d}", "frame": frame})
    return out


def export_receiver_metadata(splits: list[str], configs: list[tuple[str, int]] | None = None) -> None:
    """Archive only real JSON fields at legal K positions for each config."""
    configs = configs or [(k, l) for k, l in (("3M", 5), ("3M", 10), ("3M", 20), ("1M", 10), ("2M", 10), ("4M", 10))]
    outdir = DATA / "receiver_metadata"
    outdir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        for key, gop in configs:
            if split != "test" and (key != "3M" or gop != 10):
                continue
            fields = None
            rows = []
            for scene in SCENES[split]:
                for frame in range(0, FRAMES, gop):
                    r = receiver_fields(key, scene, frame)
                    fields = list(r)
                    rows.append(r)
            out = outdir / f"{key}_L{gop}_{split}.csv"
            with out.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            print("receiver metadata", out, len(rows), flush=True)


if __name__ == "__main__":
    export_receiver_metadata(["val", "test"])
