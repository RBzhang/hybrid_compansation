r"""Worker-side helpers for the multi-channel audit and cache builders.

Importable without torch: the audit runs inside ``ProcessPoolExecutor`` and each
spawned Windows worker re-imports the parent module, so this file only depends
on the standard library plus numpy/cv2 (imported lazily where needed).

Nothing here modifies the raw data roots; every function only reads.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from multi_channel_spec import (
    FRAMES,
    GT_ROOT,
    HEIGHT,
    WIDTH,
    condition,
)

EXPECTED_IMAGE = (WIDTH, HEIGHT, 8)  # width, height, bit depth


def bmp_header(path: str) -> tuple[int, int, int]:
    with open(path, "rb") as handle:
        head = handle.read(30)
    if head[:2] != b"BM":
        raise ValueError("not a BMP file")
    width = int.from_bytes(head[18:22], "little", signed=True)
    height = int.from_bytes(head[22:26], "little", signed=True)
    bit_depth = int.from_bytes(head[28:30], "little")
    return width, abs(height), bit_depth


def png_header(path: str) -> tuple[int, int, int, int]:
    with open(path, "rb") as handle:
        head = handle.read(33)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG file")
    width = int.from_bytes(head[16:20], "big")
    height = int.from_bytes(head[20:24], "big")
    return width, height, head[24], head[25]


def sha256_file(path: str | Path) -> tuple[str, str, int]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return str(path), digest.hexdigest(), size


def sha256_digest(path: str | Path) -> tuple[str, int]:
    """Compact variant for ``pool.map`` (path is recovered from the input order)."""
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def sha256_hex(path: str | Path) -> str:
    return sha256_file(path)[1]


def frame_metadata_problems(path: str | Path, expected_rate_ksps: int) -> list[str]:
    problems: list[str] = []
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as error:  # noqa: BLE001 - the audit reports instead of raising
        return [f"unreadable JSON: {error}"]
    expected = {
        "frame_width": WIDTH,
        "frame_height": HEIGHT,
        "pixel_rate_hz": int(expected_rate_ksps) * 1000,
        "frame_byte_slots": 100000,
        "scan_order": "serpentine",
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            problems.append(f"{key}={payload.get(key)!r} expected {value!r}")
    for key in ("pilot_correlations", "pilot_offsets_samples"):
        if len(payload.get(key, [])) != 12:
            problems.append(f"{key} has {len(payload.get(key, []))} entries, expected 12")
    if len(payload.get("calibration_phase_radians", [])) != 9:
        problems.append(
            f"calibration_phase_radians has "
            f"{len(payload.get('calibration_phase_radians', []))} entries, expected 9"
        )
    return problems


def probe_frame(job: tuple[str, str, str, int]) -> list[str] | None:
    """Header + JSON metadata problems for one (scene, frame, condition).

    Returns ``None`` for a good record.  The payload stays tiny on purpose: 270k
    records would otherwise exhaust the Windows IPC buffers.
    """
    condition_id, bmp_path, json_path, rate_ksps = job
    problems: list[str] = []
    try:
        width, height, bit_depth = bmp_header(bmp_path)
        if (width, height, bit_depth) != EXPECTED_IMAGE:
            problems.append(f"BMP header {(width, height, bit_depth)} != {EXPECTED_IMAGE}")
    except Exception as error:  # noqa: BLE001
        problems.append(f"BMP header error: {error}")
    problems.extend(frame_metadata_problems(json_path, rate_ksps))
    if problems:
        return [condition_id, bmp_path, *problems]
    return None


def decode_u8(path: str) -> np.ndarray:
    import cv2

    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"cv2 failed to decode {path}")
    if image.ndim == 3:
        image = image[..., 0]
    if image.dtype != np.uint8:
        raise ValueError(f"{path}: dtype {image.dtype}, expected uint8")
    if image.shape != (HEIGHT, WIDTH):
        raise ValueError(f"{path}: shape {image.shape}, expected {(HEIGHT, WIDTH)}")
    return image


def raw_psnr_job(job: tuple[str, list[tuple[str, str, int]]]) -> dict:
    """Raw-vs-GT quality for one condition, in both PSNR conventions.

    ``pooled_psnr`` is ``10*log10(255^2 / mean(MSE))`` over all pixels of all
    frames; ``per_frame_psnr_mean`` is the mean of the per-frame PSNRs.  The
    upstream analysis table reports the latter, and the two differ by
    0.19-0.53 dB on this data, so both are recorded and only the like-for-like
    convention is compared.
    """
    condition_id, items = job
    total_se = 0.0
    total_pixels = 0
    per_frame_psnr: list[float] = []
    scene_se: dict[int, float] = {}
    scene_px: dict[int, int] = {}
    for gt_path, raw_path, scene in items:
        gt = decode_u8(gt_path).astype(np.float32)
        raw = decode_u8(raw_path).astype(np.float32)
        if raw.shape != gt.shape:
            raise ValueError(f"shape mismatch {raw_path} {raw.shape} vs {gt.shape}")
        diff = raw - gt
        se = float(np.square(diff).sum())
        total_se += se
        total_pixels += diff.size
        scene_se[scene] = scene_se.get(scene, 0.0) + se
        scene_px[scene] = scene_px.get(scene, 0) + diff.size
        frame_mse = max(se / diff.size, 1e-10)
        per_frame_psnr.append(10.0 * np.log10(255.0 ** 2 / frame_mse))
    mse = total_se / max(total_pixels, 1)
    return {
        "condition_id": condition_id,
        "frames": len(items),
        "mse": mse,
        "pooled_psnr": 10.0 * np.log10(255.0 ** 2 / max(mse, 1e-12)),
        "per_frame_psnr_mean": float(np.mean(per_frame_psnr)),
        "per_frame_psnr_sd": float(np.std(per_frame_psnr)),
        "per_scene_psnr": {
            f"{scene:03d}": 10.0 * np.log10(
                255.0 ** 2 / max(scene_se[scene] / max(scene_px[scene], 1), 1e-12)
            )
            for scene in scene_se
        },
    }


def clean_bridge_job(job: tuple[str, int, int]) -> dict:
    """Compare ``clean.npy`` scenes ``[start, stop)`` against the GT PNGs."""
    cache_path, start, stop = job
    array = np.load(cache_path, mmap_mode="r")
    mismatches = 0
    first = None
    for scene in range(start, stop):
        for frame in range(FRAMES):
            gt = decode_u8(str(GT_ROOT / f"{scene:03d}" / f"{frame:08d}.png"))
            if not np.array_equal(array[scene, frame], gt):
                mismatches += 1
                if first is None:
                    first = f"{scene:03d}/{frame:08d}"
    return {"scenes": [start, stop], "mismatches": mismatches, "first_mismatch": first}


def noisy_bridge_job(job: tuple[str, str, int, int]) -> dict:
    """Compare ``noisy_<rate>.npy`` scenes ``[start, stop)`` against the raw BMPs."""
    condition_id, cache_path, start, stop = job
    spec = condition(condition_id)
    array = np.load(cache_path, mmap_mode="r")
    mismatches = 0
    first = None
    for scene in range(start, stop):
        for frame in range(FRAMES):
            raw = decode_u8(str(spec.image_root / f"{scene:03d}" / f"{frame:08d}.bmp"))
            if not np.array_equal(array[scene, frame], raw):
                mismatches += 1
                if first is None:
                    first = f"{scene:03d}/{frame:08d}"
    return {"condition_id": condition_id, "scenes": [start, stop],
            "mismatches": mismatches, "first_mismatch": first}


def decode_scene_job(job: tuple[str, int, str, str]) -> tuple[int, str]:
    """Decode one scene's 100 frames into a preallocated memmap."""
    out_path, scene, source_root, ext = job
    array = np.lib.format.open_memmap(out_path, mode="r+")
    for frame in range(FRAMES):
        source = Path(source_root) / f"{scene:03d}" / f"{frame:08d}{ext}"
        array[scene, frame] = decode_u8(str(source))
    array.flush()
    scene_digest = hashlib.sha256(np.asarray(array[scene]).tobytes()).hexdigest()[:16]
    del array
    return scene, scene_digest
