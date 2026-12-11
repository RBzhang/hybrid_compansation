r"""Per-frame metrics for the recovered -30 dB condition (2026-12-11).

Reads the fixed PRAF-S dump for the 2,430 non-reference frames, runs the newly
trained matched NAFNet on all 2,700 test frames (including reference positions,
using only the real noisy input), and writes per-frame and per-scene metrics.

No GT is used as model input. The reference frames are kept as GT only for the
Hybrid/Ideal outputs, exactly as in the system comparison.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_figures_wired7 as base

ROOT = base.ROOT
DATA = ROOT / "data" / "metaiot_received_dataset"
META = DATA / "metadata_wired8"
CACHE = ROOT / "data" / "array_cache_wired8_neg30"
NAFNET = ROOT / "runs" / "nafnet_neg30_v1" / "best.pt"
PRAF = ROOT / "runs" / "window_v3_mixed_distill_nofilm_heavy_275k"
OUT = ROOT / "runs" / "paper_figures_wired8_20261211" / "neg30"
CONDITION = "-30dB"
A = 30


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dump", default=str(PRAF / "test_neg30.samples.jsonl"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    import torch
    from losses import ssim_per_sample
    from models import build_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = [row for row in read_jsonl(META / "test.jsonl") if row["condition"] == CONDITION]
    if len(records) != 2700:
        raise ValueError(f"expected 2700 test frames, got {len(records)}")
    test = {(int(row["sequence_id"]), int(row["frame"])): row for row in records}
    dump_rows = read_jsonl(Path(args.dump))
    if len(dump_rows) != 2430:
        raise ValueError(f"PRAF dump has {len(dump_rows)} rows")
    dump = {(int(row["sequence_id"]), int(row["frame"])): row for row in dump_rows}
    expected_nonref = {(seq, frame) for (seq, frame), row in test.items() if not row["is_key"]}
    if set(dump) != expected_nonref:
        raise ValueError("PRAF dump keys do not match the non-reference set")

    clean = np.load(CACHE / "clean.npy", mmap_mode="r")
    noisy = np.load(CACHE / "noisy" / "-30dB.npy", mmap_mode="r")
    model = build_model("nafnet", base=32).to(device)
    model.load_state_dict(torch.load(NAFNET, map_location=device, weights_only=False)["model"])
    model.eval()

    rows = []
    sequences = list(range(243, 270))
    with torch.no_grad():
        for sequence in sequences:
            for start in range(0, 100, args.batch_size):
                frames = list(range(start, min(start + args.batch_size, 100)))
                noisy_u8 = np.stack([np.asarray(noisy[sequence, frame]) for frame in frames])
                clean_u8 = np.stack([np.asarray(clean[sequence, frame]) for frame in frames])
                noisy_t = torch.from_numpy(noisy_u8).to(device).float().div_(255.0).unsqueeze(1)
                clean_t = torch.from_numpy(clean_u8).to(device).float().div_(255.0).unsqueeze(1)
                with torch.autocast(device_type=device.type, dtype=torch.float16,
                                    enabled=device.type == "cuda"):
                    sfp = model(noisy_t, None, None, None)["restored"].float().clamp(0.0, 1.0)
                raw_mse = (noisy_t - clean_t).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
                sfp_mse = (sfp - clean_t).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
                raw_psnr = 10.0 * torch.log10(1.0 / raw_mse)
                sfp_psnr = 10.0 * torch.log10(1.0 / sfp_mse)
                raw_ssim = ssim_per_sample(noisy_t, clean_t)
                sfp_ssim = ssim_per_sample(sfp, clean_t)
                for index, frame in enumerate(frames):
                    key = (sequence, frame)
                    is_ref = bool(test[key]["is_key"])
                    if is_ref:
                        praf_psnr, praf_mse, praf_ssim = np.inf, 0.0, 1.0
                        source = "GT_reference"
                    else:
                        item = dump[key]
                        praf_psnr = float(item["psnr"])
                        praf_mse = float((float(item["rmse_255"]) / 255.0) ** 2)
                        praf_ssim = float(item["ssim"])
                        source = "PRAF-S"
                    rows.append({
                        "condition": CONDITION,
                        "attenuation_db": A,
                        "sequence_id": sequence,
                        "frame": frame,
                        "is_reference": is_ref,
                        "raw_psnr": float(raw_psnr[index]),
                        "raw_mse": float(raw_mse[index]),
                        "raw_ssim": float(raw_ssim[index]),
                        "sfp_psnr": float(sfp_psnr[index]),
                        "sfp_mse": float(sfp_mse[index]),
                        "sfp_ssim": float(sfp_ssim[index]),
                        "hybrid_psnr": praf_psnr,
                        "hybrid_mse": praf_mse,
                        "hybrid_ssim": praf_ssim,
                        "hybrid_source": source,
                        "ideal_psnr": np.inf,
                        "ideal_mse": 0.0,
                        "ideal_ssim": 1.0,
                    })

    def aggregate(method: str, scope: str) -> dict:
        subset = rows if scope == "full" else [row for row in rows if not row["is_reference"]]
        mse = np.array([row[f"{method}_mse"] for row in subset])
        ssim = np.array([row[f"{method}_ssim"] for row in subset])
        psnr = [row[f"{method}_psnr"] for row in subset if np.isfinite(row[f"{method}_psnr"])]
        return {
            "method": method, "scope": scope, "n": len(subset),
            "ssim": round(float(ssim.mean()), 6),
            "mse": round(float(mse.mean()), 9),
            "pooled_psnr": None if mse.mean() == 0 else round(float(10 * np.log10(1 / mse.mean())), 4),
            "mean_frame_psnr_finite": round(float(np.mean(psnr)), 4) if psnr else None,
            "q25": round(float(np.mean([
                (row[f"{method}_psnr"] >= 25.0 or row[f"{method}_psnr"] == np.inf)
                and row[f"{method}_ssim"] >= 0.90 for row in subset])), 6),
            "q30": round(float(np.mean([
                (row[f"{method}_psnr"] >= 30.0 or row[f"{method}_psnr"] == np.inf)
                and row[f"{method}_ssim"] >= 0.95 for row in subset])), 6),
            "lossless_frames": int(sum(1 for row in subset if row[f"{method}_psnr"] == np.inf)),
        }

    aggregates = {f"{m}/{s}": aggregate(m, s) for m in ("raw", "sfp", "hybrid", "ideal")
                  for s in ("full", "simulated")}

    # per-scene
    scene_rows = []
    for sequence in sequences:
        full = [row for row in rows if row["sequence_id"] == sequence]
        sim = [row for row in full if not row["is_reference"]]
        item = {"condition": CONDITION, "attenuation_db": A, "sequence_id": sequence,
                "full_frames": len(full), "simulated_frames": len(sim)}
        for method in ("raw", "sfp", "hybrid", "ideal"):
            for scope, subset in (("full", full), ("sim", sim)):
                item[f"{method}_ssim_{scope}"] = round(float(np.mean([r[f"{method}_ssim"] for r in subset])), 6)
                item[f"{method}_mse_{scope}"] = round(float(np.mean([r[f"{method}_mse"] for r in subset])), 9)
                item[f"{method}_q25_{scope}"] = round(float(np.mean([
                    (r[f"{method}_psnr"] >= 25.0 or r[f"{method}_psnr"] == np.inf)
                    and r[f"{method}_ssim"] >= 0.90 for r in subset])), 6)
        scene_rows.append(item)

    with (OUT / "frames_neg30.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = list(rows[0].keys())
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            item = dict(row)
            for method in ("raw", "sfp", "hybrid", "ideal"):
                item[f"{method}_psnr"] = "inf" if np.isinf(row[f"{method}_psnr"]) else round(row[f"{method}_psnr"], 6)
                item[f"{method}_mse"] = round(row[f"{method}_mse"], 9)
                item[f"{method}_ssim"] = round(row[f"{method}_ssim"], 6)
            writer.writerow(item)
    with (OUT / "scenes_neg30.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scene_rows[0].keys()))
        writer.writeheader()
        writer.writerows(scene_rows)

    summary = {
        "condition": CONDITION, "attenuation_db": A,
        "frames_full": len(rows), "frames_simulated": sum(1 for row in rows if not row["is_reference"]),
        "frames_reference": sum(1 for row in rows if row["is_reference"]),
        "aggregates": aggregates,
        "hashes": {
            "nafnet": sha256(NAFNET),
            "praf_dump": sha256(Path(args.dump)),
            "clean": sha256(CACHE / "clean.npy"),
            "noisy": sha256(CACHE / "noisy" / "-30dB.npy"),
        },
        "notes": [
            "PRAF-S condition id is not in the original map; the loader falls back to 0. "
            "The final model is no-FiLM and the A1 ablation showed a very small condition-id effect.",
            "Reference frames use GT for Hybrid/Ideal by definition; Analog+SFP never reads GT.",
            "The new NAFNet is trained for 10k steps on -30 dB only, train split, val-selected best.",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    print(json.dumps(aggregates, indent=2, ensure_ascii=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
