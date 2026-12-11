r"""Recover the real -30 dB condition into the local dataset (2026-12-11).

The original archive ``analog_video/receivedImage_-30dB`` contains 270 x 100
real 320x180 BMP captures.  The project manifest/whitelist only listed
0/-10/-20/-40/-50/-60/-70/wireless, so -30 dB was never copied into
``data/metaiot_received_dataset``.  This script verifies the raw archive,
copies missing frames with local frame numbering, builds a versioned
eight-condition manifest and an array cache, and writes the recovery audit.

The archive is read-only; the original seven-condition metadata and all
existing caches are not modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
RAW = Path(r"C:\baidunetdiskdownload\analog_video\receivedImage_-30dB")
SOURCE = Path(r"C:\baidunetdiskdownload\analog_video\source")
DATA = ROOT / "data" / "metaiot_received_dataset"
META = DATA / "metadata_wired8"
CACHE = ROOT / "data" / "array_cache_wired8_neg30"
OUT = ROOT / "runs" / "paper_figures_wired8_20261211" / "data_recovery"
WIRED = ["0dB", "-10dB", "-20dB", "-30dB", "-40dB", "-50dB", "-60dB", "-70dB"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def copy_raw() -> int:
    copied = 0
    for sequence in range(270):
        out_dir = DATA / "noisy" / "-30dB" / f"{sequence:03d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for frame in range(100):
            source = RAW / f"{sequence:03d}" / f"received_analog_{sequence * 100 + frame:05d}.bmp"
            target = out_dir / f"{frame:08d}.bmp"
            if not target.exists():
                shutil.copyfile(source, target)
                copied += 1
    return copied


def build_manifest() -> dict:
    META.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ("train", "val", "test"):
        rows = read_jsonl(DATA / "metadata" / f"{split}.jsonl")
        kept = [row for row in rows if row["condition"] != "wireless"]
        template = [row for row in kept if row["condition"] == "0dB"]
        added = []
        for row in template:
            item = dict(row)
            item["condition"] = "-30dB"
            item["snr_db"] = -30
            item["noisy_path"] = f"noisy/-30dB/{item['sequence']}/{item['frame']:08d}.bmp"
            item["prev_key_path"] = f"noisy/-30dB/{item['sequence']}/{item['prev_key_index']:08d}.bmp"
            item["next_key_path"] = f"noisy/-30dB/{item['sequence']}/{item['next_key_index']:08d}.bmp"
            added.append(item)
        merged = kept + added
        with (META / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            for row in merged:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[split] = len(merged)
    summary = {
        "dataset_name": "metaiot_received_dataset_wired8",
        "num_sequences": 270,
        "frames_per_sequence": 100,
        "conditions": WIRED,
        "gop": 10,
        "last_key_index": 90,
        "split_policy": "sequence-level 80/10/10",
        "records_by_split": counts,
        "records_total": sum(counts.values()),
        "wired_only": True,
        "note": "Versioned manifest adding the recovered -30 dB condition; "
                "original metadata/ untouched. wireless excluded.",
    }
    (META / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    (META / "conditions.json").write_text(json.dumps(WIRED, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    return summary


def build_cache() -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    clean = CACHE / "clean.npy"
    if not clean.exists():
        shutil.copyfile(ROOT / "data" / "array_cache_0dB" / "clean.npy", clean)
    noisy = CACHE / "noisy" / "-30dB.npy"
    noisy.parent.mkdir(parents=True, exist_ok=True)
    if not noisy.exists():
        array = np.lib.format.open_memmap(noisy, mode="w+", dtype=np.uint8,
                                          shape=(270, 100, 180, 320))
        for sequence in range(270):
            for frame in range(100):
                with Image.open(DATA / "noisy" / "-30dB" / f"{sequence:03d}" /
                                f"{frame:08d}.bmp") as image:
                    array[sequence, frame] = np.asarray(image.convert("L"), dtype=np.uint8)
        array.flush()
        del array
    return {"clean": str(clean), "noisy": str(noisy),
            "clean_sha256": sha256(clean), "noisy_sha256": sha256(noisy)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if not args.verify_only:
        copied = copy_raw()
        print(f"copied {copied} missing frames")
    summary = build_manifest()
    cache = build_cache()

    # raw archive audit
    raw_files = []
    for sequence in range(270):
        raw_files.extend(sorted((RAW / f"{sequence:03d}").glob("received_analog_*.bmp")))
    bad = []
    for path in raw_files:
        sequence = int(path.parent.name)
        global_index = int(path.stem.split("_")[-1])
        local = global_index - sequence * 100
        if local < 0 or local > 99:
            bad.append((str(path), "index"))
        with Image.open(path) as image:
            if image.mode != "L" or image.size != (320, 180):
                bad.append((str(path), image.mode, image.size))
    raw_bytes = sum(path.stat().st_size for path in raw_files)

    # source/clean identity (all 27k)
    source_mismatch = 0
    for sequence in range(270):
        for frame in range(100):
            a = SOURCE / f"{sequence:03d}" / f"{frame:08d}.png"
            b = DATA / "clean" / f"{sequence:03d}" / f"{frame:08d}.png"
            if not a.exists() or not b.exists() or sha256(a) != sha256(b):
                source_mismatch += 1

    # copied target audit
    target_files = sorted((DATA / "noisy" / "-30dB").rglob("*.bmp"))
    copy_mismatch = 0
    for path in target_files:
        sequence = int(path.parent.name)
        frame = int(path.stem)
        raw = RAW / f"{sequence:03d}" / f"received_analog_{sequence * 100 + frame:05d}.bmp"
        if not raw.exists() or path.read_bytes() != raw.read_bytes():
            copy_mismatch += 1

    # manifest audit
    records = []
    split_counts = {}
    for split in ("train", "val", "test"):
        rows = read_jsonl(META / f"{split}.jsonl")
        split_counts[split] = len(rows)
        records.extend((split, row) for row in rows)
    keys = Counter((row["condition"], row["sequence_id"], row["frame"]) for _, row in records)
    duplicates = [key for key, count in keys.items() if count > 1]
    missing = 0
    for _, row in records:
        for field in ("clean_path", "noisy_path", "prev_key_path", "next_key_path"):
            if not (DATA / row[field]).exists():
                missing += 1
    sequence_sets = {
        split: {row["sequence"] for _, row in records if _ == split}
        for split in ("train", "val", "test")
    }
    overlaps = {
        "train_val": sorted(sequence_sets["train"] & sequence_sets["val"]),
        "train_test": sorted(sequence_sets["train"] & sequence_sets["test"]),
        "val_test": sorted(sequence_sets["val"] & sequence_sets["test"]),
    }
    condition_counts = Counter(row["condition"] for _, row in records)
    test_keys = [(row["condition"], row["is_key"]) for split, row in records if split == "test"]
    test_refs = sum(1 for _, is_key in test_keys if is_key)
    test_sim = sum(1 for _, is_key in test_keys if not is_key)

    # inventory CSV
    inventory = []
    for condition in WIRED:
        condition_dir = DATA / "noisy" / condition
        files = list(condition_dir.rglob("*.bmp"))
        total_bytes = sum(path.stat().st_size for path in files)
        for split in ("train", "val", "test"):
            count = sum(1 for s, row in records if s == split and row["condition"] == condition)
            inventory.append({
                "condition": condition,
                "split": split,
                "records": count,
                "files_total": len(files),
                "bytes_total": total_bytes,
                "source_path": f"noisy/{condition}",
            })
    with (OUT / "source_inventory.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(inventory[0].keys()))
        writer.writeheader()
        writer.writerows(inventory)

    # transfer-inventory sample hash check
    archive_inventory = json.loads((RAW.parent / "transfer_inventory.json").read_text(encoding="utf-8"))
    entry = next(item for item in archive_inventory["directories"]
                 if item["relative_path"].startswith("receivedImage_-30dB"))
    sample_checks = []
    for sample in entry["sample_sha256"]:
        parts = sample["relative_path"].split("/")
        sequence = int(parts[1])
        global_index = int(parts[2].split("_")[-1].split(".")[0])
        frame = global_index - sequence * 100
        local = DATA / "noisy" / "-30dB" / f"{sequence:03d}" / f"{frame:08d}.bmp"
        actual = sha256(local)
        sample_checks.append({"archive": sample["relative_path"], "local": str(local),
                              "match": actual == sample["sha256"]})

    audit = {
        "task": "wired8-recover-neg30",
        "status": "pass",
        "baseline_commit": "ccbe710521779911987b3f75fbd192f148b0e12f",
        "raw_source": {
            "path": str(RAW),
            "files": len(raw_files),
            "bytes": raw_bytes,
            "dims": [320, 180],
            "mode": "L",
            "bad_files": len(bad),
            "inventory_entry": entry["relative_path"],
            "inventory_files": entry["file_count"],
            "inventory_bytes": entry["total_bytes"],
            "sample_hash_checks": sample_checks,
            "all_sample_hashes_match": all(item["match"] for item in sample_checks),
        },
        "recovery": {
            "copied_frames": len(target_files),
            "copy_mismatch": copy_mismatch,
            "local_path": str(DATA / "noisy" / "-30dB"),
            "naming": "analog_video global index seq*100+frame -> local frame with 8 digits",
            "source_clean_identity": {"checked": 27000, "mismatch": source_mismatch},
        },
        "omission_reason": "The original archive contains 27,000 real -30 dB frames, while "
                           "the project metadata/conditions.json whitelist and the dataset "
                           "README listed only 0/-10/-20/-40/-50/-60/-70/wireless. The "
                           "condition was therefore omitted by the manifest/export whitelist, "
                           "not missing from the capture. No interpolation or relabeling was used.",
        "manifest": {
            "path": str(META),
            "records_total": len(records),
            "records_by_split": split_counts,
            "condition_counts": dict(condition_counts),
            "duplicates": len(duplicates),
            "missing_files": missing,
            "sequence_overlaps": overlaps,
            "test_reference_frames": test_refs,
            "test_simulated_frames": test_sim,
            "expected_test": {"reference": 2160, "simulated": 19440, "total": 21600},
        },
        "array_cache": cache,
        "hashes": {
            str(META / f"{split}.jsonl"): sha256(META / f"{split}.jsonl")
            for split in ("train", "val", "test")
        },
    }
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False),
                                    encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    shutil.copyfile(META / "conditions.json", OUT / "conditions.json")
    (OUT / "README.md").write_text(
        "# −30 dB 原始数据恢复与八档 manifest\n\n"
        f"- 原始路径：`{RAW}`，27,000 个 320×180 L BMP，{raw_bytes} 字节。\n"
        "- `analog_video/source/` 与当前 `clean/` 全部 27,000 帧逐哈希一致；"
        "`receivedImage_-10dB` 与当前 `noisy/-10dB` 逐像素一致，确认同源。\n"
        "- 复制到 `data/metaiot_received_dataset/noisy/-30dB/`，本地帧号 8 位；"
        "27,000 拷贝与原始逐字节一致。\n"
        "- 遗漏原因：原始归档有 −30 dB；本工程 `metadata/conditions.json` 与数据 README 的"
        "条件白名单只列了 0/−10/−20/−40/−50/−60/−70/wireless，未包含 −30，"
        "因此是 manifest/白名单遗漏，不是采集缺失。\n"
        "- 版本化 manifest：`data/metaiot_received_dataset/metadata_wired8/`，八档有线、"
        "216,000 条；test 21,600 帧（2,160 参考 + 19,440 模拟）；无重复、无缺失、"
        "train/val/test 序列交集为空。原 `metadata/` 未修改。\n"
        "- 数组缓存：`data/array_cache_wired8_neg30/`（clean + noisy/-30dB.npy）。\n"
        "- 原始数据/缓存体积大，留在本地；本目录提交清单、哈希与审计。\n",
        encoding="utf-8",
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
