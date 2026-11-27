from __future__ import annotations

import argparse
import json
from pathlib import Path

from data import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--metadata-dir", default=None, help="defaults to <data-root>/metadata")
    parser.add_argument("--max-records", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.data_root)
    metadata_dir = Path(args.metadata_dir) if args.metadata_dir else root / "metadata"
    split_records = {}
    errors: list[str] = []
    stats = {
        "non_key_self_reference": 0,
        "non_key_without_future_key": 0,
        "key_index_off_gop_grid": 0,
        "is_key_flag_mismatch": 0,
        "prev_key_index_mismatch": 0,
        "next_key_path_mismatch": 0,
    }
    for split in ("train", "val", "test"):
        records = read_jsonl(metadata_dir / f"{split}.jsonl")
        if args.max_records > 0:
            records = records[: args.max_records]
        split_records[split] = records
        for record in records:
            for key in ("clean_path", "noisy_path", "prev_key_path", "next_key_path"):
                path = root / record[key]
                if not path.exists():
                    errors.append(f"{split}: missing {path}")
            if record.get("sequence") != f"{int(record['sequence_id']):03d}":
                errors.append(f"{split}: sequence mismatch {record}")
            if int(record["next_key_index"]) < int(record["prev_key_index"]):
                errors.append(f"{split}: key order error {record}")

            gop = int(record["gop"])
            frame = int(record["frame"])
            prev_index = int(record["prev_key_index"])
            next_index = int(record["next_key_index"])
            expected_is_key = frame % gop == 0
            if bool(record["is_key"]) != expected_is_key:
                stats["is_key_flag_mismatch"] += 1
            if prev_index % gop != 0 or next_index % gop != 0:
                stats["key_index_off_gop_grid"] += 1
            if prev_index != (frame // gop) * gop:
                stats["prev_key_index_mismatch"] += 1
            expected_next_path = f"noisy/{record['condition']}/{record['sequence']}/{next_index:08d}.bmp"
            if record["next_key_path"].replace("\\", "/") != expected_next_path:
                stats["next_key_path_mismatch"] += 1
            if not expected_is_key:
                if next_index == frame:
                    stats["non_key_self_reference"] += 1
                if int(record.get("next_key_valid", 1)) == 0:
                    stats["non_key_without_future_key"] += 1
                    if next_index != prev_index:
                        errors.append(f"{split}: invalid future key but index differs {record}")
                elif next_index <= prev_index:
                    errors.append(f"{split}: future key not after previous key {record}")

    sequence_sets = {
        split: {record["sequence"] for record in records}
        for split, records in split_records.items()
    }
    intersections = {
        f"{left}_{right}": sorted(sequence_sets[left] & sequence_sets[right])
        for left, right in (("train", "val"), ("train", "test"), ("val", "test"))
    }
    summary_path = metadata_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    result = {
        "data_root": str(root),
        "metadata_dir": str(metadata_dir),
        "records_checked": {split: len(records) for split, records in split_records.items()},
        "sequence_counts": {split: len(values) for split, values in sequence_sets.items()},
        "sequence_intersections": intersections,
        "leak_and_consistency_stats": stats,
        "errors": errors[:20],
        "error_count": len(errors),
        "summary": summary,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if errors or any(intersections.values()) or stats["non_key_self_reference"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
