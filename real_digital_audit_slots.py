r"""P0-A: slot-level identity audit for the measured and ideal reference caches.

For every target frame at L in {5,10,20} (27 test scenes x non-reference frames)
and each of the eight slots (6 analogue neighbours + 2 digital keys) this exports
the source frame, source kind, real BMP SHA-256 (for measured digital sources),
flow target / reference sources, warp array identity, validity, padding,
duplication and tail flags -- following the *loader* logic actually executed by
MultiChannelDataset.__getitem__.

Outputs: audit/slot_audit.csv.gz, audit/slot_audit_summary.json
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from real_digital_spec import ANALOG_CONDITION, ANALOG_STEM, DATA, RAW_ROOT, RUN, SCENES

OFFSETS = (-3, -2, -1, 1, 2, 3)
VARIANTS = {"measured_3Mbps_90dB": "digital_3Mbps_90dB", "ideal_GT": None}


def key_indices(frame: int, gop: int, length: int = 100) -> tuple[int, int, int]:
    last_key = ((length - 1) // gop) * gop
    prev_key = (frame // gop) * gop
    next_key = min(((frame // gop) + 1) * gop, last_key)
    return prev_key, next_key, 1 if next_key > frame else 0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha_map() -> dict[tuple[str, str, int], str]:
    out = {}
    with gzip.open(DATA / "test_bmp_sha256.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out[(row["condition"], row["scene"], int(row["frame"]))] = row["bmp_sha256"]
    return out


def main() -> None:
    RUN.joinpath("audit").mkdir(parents=True, exist_ok=True)
    bmp_sha = sha_map()
    summary = json.loads((DATA / "warped_ideal" / "summary.json").read_text(encoding="utf-8"))
    counts = Counter()
    rows = []
    for variant, digital_condition in VARIANTS.items():
        for gop in (5, 10, 20):
            if digital_condition is None:
                warped_root = DATA / "warped_ideal"
                key_file = f"warped_keys_{ANALOG_STEM}_gop{gop}.npy"
                cache_id = "ideal_GT:" + key_file
            else:
                warped_root = DATA / "warped_measured" / digital_condition
                key_file = f"warped_keys_{ANALOG_STEM}_gop{gop}.npy"
                cache_id = f"{digital_condition}:{key_file}"
            key_sha = sha256_file(warped_root / key_file)
            for scene in SCENES:
                for frame in range(100):
                    if frame % gop == 0:
                        continue  # reference positions are handled by the full-video arms
                    prev_key, next_key, next_valid = key_indices(frame, gop)
                    key_slots = {prev_key: 0, next_key: 1}  # same dict literal as the loader
                    raw_positions = [int(min(max(frame + offset, 0), 99)) for offset in OFFSETS]
                    for slot, offset in enumerate(OFFSETS):
                        position = raw_positions[slot]
                        padded = int(position != frame + offset)
                        duplicate = int(raw_positions.count(position) > 1)
                        if position in key_slots:
                            key_index = key_slots[position]
                            kind = "digital_reference_measured" if digital_condition else "digital_GT_ideal"
                            source_frame = position
                            sha = (bmp_sha.get((digital_condition, f"{scene:03d}", position), "")
                                   if digital_condition else "GT")
                            flow_ref = kind
                            warp_id = f"{key_file}[:, :, {key_index}]"
                        else:
                            key_index = ""
                            kind = "teacher_only_prior"
                            source_frame = position
                            sha = ""
                            flow_ref = "teacher_only_prior"
                            warp_id = f"warped_neighbors_{ANALOG_STEM}_6ref.npy[:, :, {slot}]"
                        valid = 1
                        tail_hold_last = 0
                        rows.append([
                            variant, digital_condition or "GT", gop, f"{scene:03d}", frame,
                            f"neighbour_{slot}", offset, source_frame, kind,
                            sha, "teacher_only_prior (U1 SFP raw 24k prior)",
                            flow_ref, warp_id, cache_id, key_sha, valid, padded, duplicate,
                            int(position in key_slots), key_index, 0,
                        ])
                        counts[(variant, gop, "neighbour", kind)] += 1
                    for name, key_index, key_frame, valid in (
                        ("key_prev", 0, prev_key, 1), ("key_next", 1, next_key, next_valid)
                    ):
                        kind = "digital_reference_measured" if digital_condition else "digital_GT_ideal"
                        sha = (bmp_sha.get((digital_condition, f"{scene:03d}", key_frame), "")
                               if digital_condition else "GT")
                        duplicate = int(prev_key == next_key and name == "key_next")
                        tail = int(valid == 0)
                        rows.append([
                            variant, digital_condition or "GT", gop, f"{scene:03d}", frame,
                            name, "", key_frame, kind, sha,
                            "teacher_only_prior (U1 SFP raw 24k prior)",
                            f"flow from teacher prior target to {kind}", f"{key_file}[:, :, {key_index}]",
                            cache_id, key_sha, valid, 0, duplicate, 0, key_index, tail,
                        ])
                        counts[(variant, gop, "key", kind)] += 1
    header = ["variant", "ref_condition", "L", "scene", "target_frame", "slot", "offset",
              "source_frame", "source_kind", "source_bmp_sha256", "flow_target_source",
              "flow_reference_source", "warp_array_identity", "key_cache", "key_cache_sha256",
              "valid", "padded", "duplicated_source", "replaced_by_digital", "key_index",
              "tail_hold_last"]
    out = RUN / "audit" / "slot_audit.csv.gz"
    with gzip.open(out, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)

    payload = {
        "kind": "real_digital_slot_audit",
        "rows": len(rows), "targets": len(rows) // 8,
        "variants": list(VARIANTS),
        "L": [5, 10, 20],
        "notes": [
            "neighbour slots whose anchor position lands on prev/next Key are replaced by the "
            "digital key slot exactly as the loader does (replaced_by_digital=1)",
            "analog neighbour slots are teacher-only prior warps, independent of the reference",
            "padded=1 when the offset was clamped to [0,99]; duplicated_source=1 when two "
            "neighbour slots resolve to the same source frame",
            "tail: for frames after the last Key next_key==prev_key and valid=0 (hold-last duplicate)",
            "measured rows carry the SHA-256 of the real digital BMP used as source",
        ],
        "counts": {f"{k[0]}|L{k[1]}|{k[2]}|{k[3]}": v for k, v in sorted(counts.items())},
    }
    (RUN / "audit" / "slot_audit_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("slot audit rows", len(rows), "->", out, "size MB", round(out.stat().st_size / 1e6, 1))


if __name__ == "__main__":
    main()
