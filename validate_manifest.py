from __future__ import annotations

import argparse
import json
from pathlib import Path

from data import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--max-records", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.data_root)
    split_records = {}
    errors: list[str] = []
    for split in ("train", "val", "test"):
        records = read_jsonl(root / "metadata" / f"{split}.jsonl")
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

    sequence_sets = {
        split: {record["sequence"] for record in records}
        for split, records in split_records.items()
    }
    intersections = {
        f"{left}_{right}": sorted(sequence_sets[left] & sequence_sets[right])
        for left, right in (("train", "val"), ("train", "test"), ("val", "test"))
    }
    summary = json.loads((root / "metadata" / "summary.json").read_text(encoding="utf-8"))
    result = {
        "data_root": str(root),
        "records_checked": {split: len(records) for split, records in split_records.items()},
        "sequence_counts": {split: len(values) for split, values in sequence_sets.items()},
        "sequence_intersections": intersections,
        "errors": errors[:20],
        "error_count": len(errors),
        "summary": summary,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if errors or any(intersections.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
