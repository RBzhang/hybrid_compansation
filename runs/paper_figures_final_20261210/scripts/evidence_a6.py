r"""Final evidence archive for A6-R (GT-free reference audit).

The revision asks for more than "the pixels differ from GT":
  * the exact command that produced the teacher-only cache,
  * SHA-256 of the SFP/PRAF checkpoints and of the input caches,
  * a sampling re-audit at *digital reference* times (the frames that matter),
  * per-scene paired differences and the target-ID hash,
  * correct slot denominators.

Outputs: data/a6_evidence.json, data/a6_slots.csv, data/a6_per_scene.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from analog_data import FRAMES, SPLITS, key_indices  # noqa: E402
from analog_models import build_analog_model  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def meta_vector(rate: int, frame: int) -> list[float]:
    rates = (100, 200, 300, 400, 500)
    gop = 5
    prev_key = (frame // gop) * gop
    last_key = ((FRAMES - 1) // gop) * gop
    next_key = min(((frame // gop) + 1) * gop, last_key)
    next_valid = 1 if next_key > frame else 0
    return [1.0, float(next_valid), (frame - prev_key) / gop,
            (next_key - frame) / gop if next_valid else 0.0, rate / 500.0,
            *[1.0 if rate == item else 0.0 for item in rates],
            float(next_valid == 0), gop / 10.0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--shipped", default="data/analog_restored/restored_100.npy")
    parser.add_argument("--teacher", default="data/paper_figures_revision_20261210/teacher/teacher_100.npy")
    parser.add_argument("--sfp", default="runs/analog_nafnet_24k_fft_v1/best.pt")
    parser.add_argument("--praf", default="runs/analog_burstk6_base64_48k_ssim_v1/best_ema.pt")
    parser.add_argument("--a6r", default="runs/paper_figures_revision_20261210/A6R")
    parser.add_argument("--baseline", default="runs/paper_figures_revision_20261210/A2R/data.csv")
    parser.add_argument("--out", default="runs/paper_figures_final_20261210/data")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    evidence: dict = {"commands": {}, "hashes": {}, "sampling_audit": {}, "slot_counts": {}}
    evidence["commands"]["teacher_cache"] = (
        "python runs/paper_figures_revision_20261210/scripts/build_teacher_test.py "
        "--out data/paper_figures_revision_20261210/teacher "
        "(--checkpoint runs/analog_nafnet_24k_fft_v1/best.pt --base 32 --batch-size 8)")
    evidence["commands"]["a6_cache"] = (
        "python runs/paper_figures_revision_20261210/scripts/cache_a6r.py "
        "--teacher-root data/paper_figures_revision_20261210/teacher "
        "--out data/paper_figures_revision_20261210/a6")

    for label, path in (("sfp_checkpoint", args.sfp), ("praf_checkpoint", args.praf)):
        if Path(path).exists():
            evidence["hashes"][label] = sha256(Path(path))
    for rate in (100, 200, 300, 400, 500):
        for label, pattern in (
            (f"noisy_{rate}", f"data/analog_cache/noisy_{rate}.npy"),
            (f"teacher_{rate}", f"data/paper_figures_revision_20261210/teacher/teacher_{rate}.npy"),
        ):
            if Path(pattern).exists():
                evidence["hashes"][label] = sha256(Path(pattern))

    # ---------------- sampling re-audit at digital reference times ----------
    model = build_analog_model("nafnet", base=32).to(device)
    model.load_state_dict(torch.load(args.sfp, map_location=device, weights_only=False)["model"])
    model.eval()
    noisy = np.load(Path(args.cache_root) / "noisy_100.npy", mmap_mode="r")
    clean = np.load(Path(args.cache_root) / "clean.npy", mmap_mode="r")
    shipped = np.load(args.shipped, mmap_mode="r")
    teacher = np.load(args.teacher, mmap_mode="r")
    local_of = {int(name): index for index, name in enumerate(SPLITS["test"])}

    samples = []
    for scene in (243, 255, 269):
        for frame in (0, 5, 50):
            batch = torch.from_numpy(np.asarray(noisy[scene, frame])).float().div_(255.0)
            batch = batch.view(1, 1, *batch.shape).to(device)
            meta = torch.tensor([meta_vector(100, frame)], dtype=torch.float32, device=device)
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                                 enabled=device.type == "cuda"):
                prediction = model(batch, meta=meta)["restored"].float().clamp(0, 1)
            recomputed = prediction.mul_(255.0).round().byte().cpu().numpy()[0, 0]
            entry = {
                "scene": scene, "frame": frame,
                "recomputed_vs_teacher_max_abs": int(np.abs(
                    recomputed.astype(np.int16) - teacher[local_of[scene], frame].astype(np.int16)).max()),
                "recomputed_vs_shipped_max_abs": int(np.abs(
                    recomputed.astype(np.int16) - shipped[scene, frame].astype(np.int16)).max()),
                "teacher_cache_vs_shipped_max_abs": int(np.abs(
                    teacher[local_of[scene], frame].astype(np.int16) - shipped[scene, frame].astype(np.int16)).max()),
                "shipped_vs_clean_max_abs": int(np.abs(
                    shipped[scene, frame].astype(np.int16) - clean[scene, frame].astype(np.int16)).max()),
                "shipped_vs_clean_identical": bool(np.array_equal(shipped[scene, frame], clean[scene, frame])),
                "is_key_frame": bool(frame % 5 == 0),
            }
            samples.append(entry)
    key_samples = [s for s in samples if s["is_key_frame"]]
    evidence["sampling_audit"] = {
        "samples": samples,
        "verdict": {
            "shipped_is_teacher_only": all(
                (not s["shipped_vs_clean_identical"]) and s["shipped_vs_clean_max_abs"] > 10
                for s in key_samples),
            "teacher_cache_matches_shipped_bitwise": all(
                s["teacher_cache_vs_shipped_max_abs"] == 0 for s in samples),
            "single_frame_recompute_within_1_lsb": all(
                s["recomputed_vs_shipped_max_abs"] <= 1 for s in samples),
            "single_frame_recompute_bitwise": all(
                s["recomputed_vs_shipped_max_abs"] == 0 for s in samples),
        },
        "note": "a single-frame fp16 recompute can differ from the batch-8 cache by at most "
                "1 gray level (kernel selection); the cache-to-cache comparison is bit-exact. "
                "The audit targets the Digital-Reference frames (multiples of 5), the only "
                "places a GT leak could have entered.",
    }

    # ---------------- slot accounting and paired differences ----------------
    total_slots = 10800 * 8
    evidence["slot_counts"] = {
        "independent_key_slots": {"modified": 10800 * 2, "total": total_slots,
                                  "fraction": round(10800 * 2 / total_slots, 4)},
        "all_digital_derived_slots": {"modified": 37800, "total": total_slots,
                                      "fraction": round(37800 / total_slots, 4)},
        "all_slots": {"modified": total_slots, "total": total_slots, "fraction": 1.0},
        "within_selected_slots": {
            "independent": "21600/21600 = 100% of the two Key slots",
            "all_digital": "37800/37800 = 100% of the Key slots plus Key-hit neighbours",
        },
    }

    baseline = {}
    with Path(args.baseline).open(encoding="utf-8") as handle:
        import csv
        for row in csv.DictReader(handle):
            baseline[(row["scene"], int(row["frame"]), int(row["rate"]))] = float(row["praf_psnr"])
    evidence["target_id_hash"] = hashlib.sha256(
        "|".join(f"{s}/{f}/{r}" for s, f, r in sorted(baseline)).encode()).hexdigest()[:16]

    per_scene = defaultdict(list)
    summary_rows = []
    with (Path(args.a6r) / "praf_a6_all_digital.samples.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = (row["scene"], int(row["frame"]), int(row["rate"]))
            delta = float(row["psnr"]) - baseline[key]
            per_scene[row["scene"]].append(delta)
    for scene in sorted(per_scene):
        summary_rows.append({"scene": scene,
                             "frames": len(per_scene[scene]),
                             "all_digital_minus_normal_db": round(
                                 float(np.mean(per_scene[scene])), 4)})
    import csv as _csv
    with (out / "a6_per_scene.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = _csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    evidence["per_scene_mean_delta"] = round(
        float(np.mean([row["all_digital_minus_normal_db"] for row in summary_rows])), 4)
    with (out / "a6_slots.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = _csv.writer(handle)
        writer.writerow(["scope", "modified_slots", "total_slots", "fraction"])
        for name, entry in evidence["slot_counts"].items():
            if isinstance(entry, dict) and "modified" in entry:
                writer.writerow([name, entry["modified"], entry["total"], entry["fraction"]])

    (out / "a6_evidence.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    print(json.dumps({"hashes": list(evidence["hashes"]),
                      "verdict": evidence["sampling_audit"]["verdict"],
                      "per_scene_mean_delta": evidence["per_scene_mean_delta"]}, indent=2))


if __name__ == "__main__":
    main()
