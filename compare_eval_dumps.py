"""Compare two per-sample metric dumps produced by ``evaluate.py``.

Intended use: quantify how much a protocol change (manifest fix, crop change,
metric change) moves per-frame results. Both dumps must cover the same samples.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True, help="baseline per-sample dump")
    parser.add_argument("--b", required=True, help="candidate per-sample dump")
    parser.add_argument("--label-a", default="a")
    parser.add_argument("--label-b", default="b")
    parser.add_argument("--metadata-dir", default=None, help="optional manifest used to tag tail frames")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def load_dump(path: str | Path) -> dict[tuple[str, int, int], dict]:
    rows: dict[tuple[str, int, int], dict] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            key = (record["condition"], int(record["sequence_id"]), int(record["frame"]))
            rows[key] = record
    return rows


def load_tail_flags(metadata_dir: str | Path) -> dict[tuple[str, int, int], int]:
    flags: dict[tuple[str, int, int], int] = {}
    for split in ("val", "test"):
        path = Path(metadata_dir) / f"{split}.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                flags[(record["condition"], int(record["sequence_id"]), int(record["frame"]))] = int(
                    record.get("next_key_valid", 1)
                )
    return flags


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {
        "n": len(values),
        "mean": mean(values),
        "median": ordered[len(ordered) // 2],
        "min": ordered[0],
        "max": ordered[-1],
    }


def main() -> None:
    args = parse_args()
    a = load_dump(args.a)
    b = load_dump(args.b)
    common = sorted(set(a) & set(b))
    if not common:
        raise SystemExit("no overlapping samples")
    tails = load_tail_flags(args.metadata_dir) if args.metadata_dir else {}

    per_metric: dict[str, list[float]] = {}
    delta_by_valid: dict[str, list[float]] = {"next_key_valid_1": [], "next_key_valid_0_unknown": []}
    delta_by_frame: dict[int, list[float]] = {}
    frame_deltas: list[tuple[float, str, int, int]] = []
    for key in common:
        delta = float(b[key]["psnr"]) - float(a[key]["psnr"])
        per_metric.setdefault("psnr", []).append(delta)
        per_metric.setdefault("ssim", []).append(float(b[key]["ssim"]) - float(a[key]["ssim"]))
        per_metric.setdefault("ms_ssim_std", []).append(
            float(b[key]["ms_ssim_std"]) - float(a[key]["ms_ssim_std"])
        )
        if abs(delta) > 1e-9:
            delta_by_frame.setdefault(key[2], []).append(delta)
        flag = tails.get(key)
        if flag is not None:
            delta_by_valid["next_key_valid_1" if flag else "next_key_valid_0_unknown"].append(delta)
        frame_deltas.append((delta, key[0], key[1], key[2]))

    frame_deltas.sort()
    result = {
        "a": {"path": str(args.a), "label": args.label_a},
        "b": {"path": str(args.b), "label": args.label_b},
        "count": len(common),
        "mean_metrics": {
            name: {
                "a": mean(float(a[key][name]) for key in common),
                "b": mean(float(b[key][name]) for key in common),
            }
            for name in ("psnr", "ssim", "ms_ssim", "ms_ssim_std")
            if all(name in a[key] and name in b[key] for key in common[:1])
        },
        "delta": {name: summarize(values) for name, values in per_metric.items()},
        "delta_psnr_by_next_key_valid": {
            name: summarize(values) for name, values in delta_by_valid.items() if values
        },
        "delta_psnr_by_frame_with_changes": {
            str(frame): summarize(values) for frame, values in sorted(delta_by_frame.items())
        },
        "worst_frames": [
            {"condition": cond, "sequence_id": seq, "frame": frame, "delta_psnr": delta}
            for delta, cond, seq, frame in frame_deltas[:5]
        ],
        "best_frames": [
            {"condition": cond, "sequence_id": seq, "frame": frame, "delta_psnr": delta}
            for delta, cond, seq, frame in frame_deltas[-5:]
        ],
        "frames_abs_delta_over_0p1db": sum(1 for delta, *_ in frame_deltas if abs(delta) > 0.1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
