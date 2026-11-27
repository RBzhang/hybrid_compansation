from __future__ import annotations

import argparse
import json
from pathlib import Path


CONDITIONS = ["0dB", "-10dB", "-20dB", "-40dB", "-50dB", "-60dB", "-70dB", "wireless"]


def split_for_sequence(sequence: int) -> str:
    if sequence < 216:
        return "train"
    if sequence < 243:
        return "val"
    return "test"


def make_record(
    sequence: int,
    frame: int,
    condition: str,
    gop: int,
    frames_per_sequence: int = 100,
) -> dict[str, object]:
    """Build one manifest record with a leak-free tail reference rule.

    Frames after the last real Key of a sequence have no future Key. The legacy
    rule clamped ``next_key_index`` to the final *frame* index, which made the
    last frame point at itself (a clean copy of the target when
    ``key_source=clean``) and made the preceding frames point at a non-Key
    frame. Here the future reference is clamped to the last real Key index and
    ``next_key_valid`` is cleared when no future Key exists.
    """
    last_key = ((frames_per_sequence - 1) // gop) * gop
    is_key = frame % gop == 0
    prev_frame = (frame // gop) * gop
    if is_key:
        next_frame = frame
        next_valid = 1
    else:
        next_frame = min(((frame + gop - 1) // gop) * gop, last_key)
        next_valid = int(next_frame > prev_frame)
    # Keep the nominal GOP interval as the time normaliser so ``relative_time``
    # stays monotone and comparable across frames, including the tail.
    relative_time = 0.0 if is_key else (frame - prev_frame) / gop
    snr_db = None if condition == "wireless" else int(condition.removesuffix("dB"))
    return {
        "sequence": f"{sequence:03d}",
        "sequence_id": sequence,
        "frame": frame,
        "global_index": sequence * frames_per_sequence + frame,
        "split": split_for_sequence(sequence),
        "condition": condition,
        "condition_type": "wireless" if condition == "wireless" else "snr",
        "snr_db": snr_db,
        "is_key": is_key,
        "gop": gop,
        "relative_time": relative_time,
        "clean_path": f"clean/{sequence:03d}/{frame:08d}.png",
        "noisy_path": f"noisy/{condition}/{sequence:03d}/{frame:08d}.bmp",
        "prev_key_path": f"noisy/{condition}/{sequence:03d}/{prev_frame:08d}.bmp",
        "next_key_path": f"noisy/{condition}/{sequence:03d}/{next_frame:08d}.bmp",
        "prev_key_index": prev_frame,
        "next_key_index": next_frame,
        "prev_key_valid": 1,
        "next_key_valid": next_valid,
    }


def build(output_root: Path, gop: int, frames_per_sequence: int = 100, sequences: int = 270) -> None:
    if gop <= 0:
        raise ValueError("--gop must be positive")
    if gop > frames_per_sequence:
        raise ValueError("--gop must not exceed --frames-per-sequence")
    metadata = output_root / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    records = {"train": [], "val": [], "test": []}
    for condition in CONDITIONS:
        for sequence in range(sequences):
            split = split_for_sequence(sequence)
            for frame in range(frames_per_sequence):
                records[split].append(
                    make_record(sequence, frame, condition, gop, frames_per_sequence)
                )
    for split, rows in records.items():
        with (metadata / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (metadata / "conditions.json").write_text(
        json.dumps(CONDITIONS, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    summary = {
        "dataset_name": "metaiot_received_dataset",
        "num_sequences": sequences,
        "frames_per_sequence": frames_per_sequence,
        "total_clean_frames": sequences * frames_per_sequence,
        "total_records": sum(len(rows) for rows in records.values()),
        "records_by_split": {key: len(rows) for key, rows in records.items()},
        "conditions": CONDITIONS,
        "image_size": [320, 180],
        "mode": "L",
        "gop": gop,
        "last_key_index": ((frames_per_sequence - 1) // gop) * gop,
        "split_policy": "sequence-level 80/10/10",
        "clean_root": "clean",
        "noisy_root": "noisy",
        "tail_rule": "next_key_index clamped to the last real Key; next_key_valid=0 when no future Key exists",
        "data_files_are_external": True,
    }
    (metadata / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_root / "README.md").write_text(
        f"# GOP={gop} metadata view\n\n"
        "This directory contains metadata only. Image files are read from the "
        "dataset root and array cache.\n\n"
        f"- last real Key index: {summary['last_key_index']}\n"
        f"- tail rule: {summary['tail_rule']}\n",
        encoding="utf-8",
    )
    print(f"wrote {sum(len(rows) for rows in records.values())} records to {output_root}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--gop", type=int, required=True)
    parser.add_argument("--frames-per-sequence", type=int, default=100)
    parser.add_argument("--sequences", type=int, default=270)
    args = parser.parse_args()
    build(Path(args.output_root), args.gop, args.frames_per_sequence, args.sequences)


if __name__ == "__main__":
    main()
