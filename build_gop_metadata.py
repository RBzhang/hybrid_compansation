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


def make_record(sequence: int, frame: int, condition: str, gop: int) -> dict[str, object]:
    prev_frame = (frame // gop) * gop
    next_frame = min(((frame + gop - 1) // gop) * gop, 99)
    if next_frame < prev_frame:
        next_frame = prev_frame
    span = next_frame - prev_frame
    relative_time = 0.0 if span == 0 else (frame - prev_frame) / span
    snr_db = None if condition == "wireless" else int(condition.removesuffix("dB"))
    return {
        "sequence": f"{sequence:03d}",
        "sequence_id": sequence,
        "frame": frame,
        "global_index": sequence * 100 + frame,
        "split": split_for_sequence(sequence),
        "condition": condition,
        "condition_type": "wireless" if condition == "wireless" else "snr",
        "snr_db": snr_db,
        "is_key": frame % gop == 0,
        "gop": gop,
        "relative_time": relative_time,
        "clean_path": f"clean/{sequence:03d}/{frame:08d}.png",
        "noisy_path": f"noisy/{condition}/{sequence:03d}/{frame:08d}.bmp",
        "prev_key_path": f"noisy/{condition}/{sequence:03d}/{prev_frame:08d}.bmp",
        "next_key_path": f"noisy/{condition}/{sequence:03d}/{next_frame:08d}.bmp",
        "prev_key_index": prev_frame,
        "next_key_index": next_frame,
        "prev_key_valid": 1,
        "next_key_valid": 1,
    }


def build(output_root: Path, gop: int) -> None:
    metadata = output_root / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    records = {"train": [], "val": [], "test": []}
    for condition in CONDITIONS:
        for sequence in range(270):
            split = split_for_sequence(sequence)
            for frame in range(100):
                records[split].append(make_record(sequence, frame, condition, gop))
    for split, rows in records.items():
        with (metadata / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (metadata / "conditions.json").write_text(
        json.dumps(CONDITIONS, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (metadata / "summary.json").write_text(
        json.dumps(
            {
                "dataset_name": "metaiot_received_dataset",
                "num_sequences": 270,
                "frames_per_sequence": 100,
                "total_records": sum(len(rows) for rows in records.values()),
                "records_by_split": {key: len(rows) for key, rows in records.items()},
                "conditions": CONDITIONS,
                "gop": gop,
                "split_policy": "sequence-level 80/10/10",
                "data_files_are_external": True,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (output_root / "README.md").write_text(
        f"# GOP={gop} metadata view\n\n"
        "This directory contains metadata only. Image files are read from the "
        "external dataset root and array cache.\n",
        encoding="utf-8",
    )
    print(f"wrote {sum(len(rows) for rows in records.values())} records to {output_root}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--gop", type=int, required=True)
    args = parser.parse_args()
    if args.gop <= 0:
        raise ValueError("--gop must be positive")
    build(Path(args.output_root), args.gop)


if __name__ == "__main__":
    main()
