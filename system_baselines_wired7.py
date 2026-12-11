r"""System-level baselines for the seven-condition wired batch (2026-12-11).

Implements ``docs/SYSTEM_BASELINE_COMPARISON_20261211.md``.

Systems compared on the same successful test captures (offline splice, not a
real digital PHY measurement):

* Pure Analog      : raw noisy frames at every time instant
* Analog + SFP     : NAFNet restoration from the real noisy observation only,
                     including the reference positions (no GT input)
* Proposed Hybrid  : GT at the true digital-reference positions, final no-FiLM
                     PRAF-S output elsewhere (from its per-frame dump)
* Ideal Digital    : GT at every position (lossless upper-bound assumption)

No model is trained and no weight is selected. The only new inference is the
pure-analog NAFNet pass over all 2,700 test frames per condition.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_figures_wired7 as base
import paper_figures_wired7_final as style

ROOT = base.ROOT
OUT = "runs/system_baselines_wired7_20261211"
PRAF_RUN = "runs/window_v3_mixed_distill_nofilm_heavy_275k"
CONDITIONS = [
    dict(name="0dB", key="0dB", A=0, cache="data/array_cache_0dB",
         nafnet="runs/nafnet_0dB_v1", restored="data/array_cache_restored_nafnet_0dB"),
    dict(name="-10dB", key="neg10", A=10, cache="data/array_cache_mid",
         nafnet="runs/nafnet_neg10_v1", restored="data/array_cache_restored_nafnet_neg10"),
    dict(name="-20dB", key="neg20", A=20, cache="data/array_cache_mid",
         nafnet="runs/nafnet_neg20_v1", restored="data/array_cache_restored_nafnet_neg20"),
    dict(name="-40dB", key="neg40", A=40, cache="data/array_cache_mild",
         nafnet="runs/nafnet_neg40_v1", restored="data/array_cache_restored_neg40"),
    dict(name="-50dB", key="neg50", A=50, cache="data/array_cache_severe",
         nafnet="runs/nafnet_neg50_v1", restored="data/array_cache_restored_neg50"),
    dict(name="-60dB", key="neg60", A=60, cache="data/array_cache_neg60_transfer",
         nafnet="runs/nafnet_neg60_nonkey_v1", restored="data/array_cache_restored_neg60"),
    dict(name="-70dB", key="neg70", A=70, cache="data/array_cache_severe",
         nafnet="runs/nafnet_neg70_nonkey_v1", restored="data/array_cache_restored_neg70"),
]
A_VALUES = [0, 10, 20, 40, 50, 60, 70]
TEST_SEQUENCES = list(range(243, 270))
FRAMES = 100
BATCH = 16
SEED = 20261211


def rel(path: str | Path) -> str:
    return base.rel(path)


def sha256(path: str | Path) -> str:
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    base.write_csv(path, list(rows[0].keys()), rows)


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def json_number(value: float | None) -> float | None:
    if value is None:
        return None
    if np.isinf(value):
        return None
    return float(value)


def aggregate(rows: list[dict], method: str, scope: str) -> dict:
    subset = rows if scope == "full" else [row for row in rows if not row["is_reference"]]
    psnr = [row[f"{method}_psnr"] for row in subset if np.isfinite(row[f"{method}_psnr"])]
    mse = [row[f"{method}_mse"] for row in subset]
    ssim = [row[f"{method}_ssim"] for row in subset]
    lossless = [row[f"{method}_psnr"] == np.inf for row in subset]
    q25 = np.mean([(row[f"{method}_psnr"] >= 25.0 or row[f"{method}_psnr"] == np.inf)
                   and row[f"{method}_ssim"] >= 0.90 for row in subset])
    q30 = np.mean([(row[f"{method}_psnr"] >= 30.0 or row[f"{method}_psnr"] == np.inf)
                   and row[f"{method}_ssim"] >= 0.95 for row in subset])
    mean_mse = float(np.mean(mse))
    pooled = float("inf") if mean_mse == 0 else float(10.0 * np.log10(1.0 / mean_mse))
    return {
        "method": method,
        "scope": scope,
        "n": len(subset),
        "lossless_frames": int(sum(lossless)),
        "ssim": round(float(np.mean(ssim)), 6),
        "mse": round(mean_mse, 9),
        "pooled_psnr": json_number(pooled),
        "pooled_psnr_is_infinite": bool(np.isinf(pooled)),
        "mean_frame_psnr_finite": round(float(np.mean(psnr)), 4) if psnr else None,
        "q25": round(float(q25), 6),
        "q30": round(float(q30), 6),
    }


def main() -> None:
    out = (ROOT / OUT).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- metadata / identity audit ----------------
    metadata = {}
    for split in ("train", "val", "test"):
        metadata[split] = read_jsonl(ROOT / "data/metaiot_received_dataset/metadata" / f"{split}.jsonl")
    test_rows = metadata["test"]
    by_condition: dict[str, list[dict]] = {c["name"]: [] for c in CONDITIONS}
    for row in test_rows:
        if row["condition"] in by_condition:
            by_condition[row["condition"]].append(row)
    for condition in CONDITIONS:
        name = condition["name"]
        rows = by_condition[name]
        if len(rows) != 2700:
            raise ValueError(f"{name}: expected 2700 test frames, got {len(rows)}")
        refs = [row for row in rows if row["is_key"]]
        sim = [row for row in rows if not row["is_key"]]
        if len(refs) != 270 or len(sim) != 2430:
            raise ValueError(f"{name}: refs={len(refs)} sim={len(sim)}")
        scenes = {int(row["sequence_id"]) for row in rows}
        if len(scenes) != 27:
            raise ValueError(f"{name}: expected 27 scenes, got {len(scenes)}")
        for row in rows:
            seq = int(row["sequence_id"])
            frame = int(row["frame"])
            expected_key = frame % 10 == 0
            if bool(row["is_key"]) != expected_key:
                raise ValueError(f"{name}: is_key mismatch at {seq}/{frame}")
            if int(row["prev_key_index"]) != (frame // 10) * 10:
                raise ValueError(f"{name}: prev_key_index mismatch")
            if expected_key:
                if int(row["next_key_index"]) != frame:
                    raise ValueError(f"{name}: Key next_key_index mismatch")
            else:
                expected_next = min(((frame // 10) + 1) * 10, 90)
                if int(row["next_key_index"]) != expected_next:
                    raise ValueError(f"{name}: next_key_index mismatch")

    # ---------------- PRAF-S dump identity ----------------
    hybrid = {}
    for condition in CONDITIONS:
        name = condition["name"]
        path = ROOT / PRAF_RUN / f"test_{condition['key']}.samples.jsonl"
        rows = read_jsonl(path)
        if len(rows) != 2430:
            raise ValueError(f"{name}: PRAF dump has {len(rows)} rows")
        keys = [(int(row["sequence_id"]), int(row["frame"])) for row in rows]
        if len(set(keys)) != 2430:
            raise ValueError(f"{name}: duplicate PRAF dump keys")
        expected = {(int(row["sequence_id"]), int(row["frame"]))
                    for row in by_condition[name] if not row["is_key"]}
        if set(keys) != expected:
            raise ValueError(f"{name}: PRAF dump keys do not match non-reference set")
        hybrid[name] = {(int(row["sequence_id"]), int(row["frame"])): row for row in rows}

    # ---------------- model / checkpoint hashes ----------------
    checkpoint_paths = [PRAF_RUN + "/best.pt"] + [c["nafnet"] + "/best.pt" for c in CONDITIONS]
    checkpoint_hashes = {path: sha256(ROOT / path) for path in checkpoint_paths}

    # ---------------- existing restored-cache GT audit ----------------
    restored_audit = {}
    for condition in CONDITIONS:
        name = condition["name"]
        restored = np.load(ROOT / condition["restored"] / "restored.npy", mmap_mode="r")
        clean = np.load(ROOT / condition["cache"] / "clean.npy", mmap_mode="r")
        keys = [(seq, frame) for seq in TEST_SEQUENCES for frame in range(FRAMES) if frame % 10 == 0]
        equal = 0
        for seq, frame in keys:
            if np.array_equal(np.asarray(restored[seq, frame]), np.asarray(clean[seq, frame])):
                equal += 1
        restored_audit[name] = {
            "path": condition["restored"] + "/restored.npy",
            "bytes": (ROOT / condition["restored"] / "restored.npy").stat().st_size,
            "sha256": sha256(ROOT / condition["restored"] / "restored.npy"),
            "key_positions": len(keys),
            "key_positions_equal_gt": equal,
            "gt_leak_fraction": round(equal / len(keys), 4),
            "used_for_analog_sfp": False,
            "reason": "build_restored_cache.py initialises output with clean and skips Key "
                      "frames, so Key positions are GT; not a pure-analog cache",
        }

    # ---------------- new pure-analog SFP pass + raw metrics ----------------
    import torch
    from losses import ssim_per_sample
    from models import build_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows_out: list[dict] = []
    sfp_key_matches = {c["name"]: 0 for c in CONDITIONS}
    sfp_key_total = {c["name"]: 0 for c in CONDITIONS}
    started = time.perf_counter()

    for condition in CONDITIONS:
        name = condition["name"]
        clean = np.load(ROOT / condition["cache"] / "clean.npy", mmap_mode="r")
        noisy = np.load(ROOT / condition["cache"] / "noisy" / f"{name}.npy", mmap_mode="r")
        model = build_model("nafnet", base=32).to(device)
        model.load_state_dict(torch.load(ROOT / condition["nafnet"] / "best.pt",
                                         map_location=device, weights_only=False)["model"])
        model.eval()
        with torch.no_grad():
            for sequence in TEST_SEQUENCES:
                for start in range(0, FRAMES, BATCH):
                    frames = list(range(start, min(start + BATCH, FRAMES)))
                    noisy_u8 = np.stack([np.asarray(noisy[sequence, frame]) for frame in frames])
                    clean_u8 = np.stack([np.asarray(clean[sequence, frame]) for frame in frames])
                    noisy_t = torch.from_numpy(noisy_u8).to(device).float().div_(255.0).unsqueeze(1)
                    clean_t = torch.from_numpy(clean_u8).to(device).float().div_(255.0).unsqueeze(1)
                    with torch.autocast(device_type=device.type, dtype=torch.float16,
                                        enabled=device.type == "cuda"):
                        sfp = model(noisy_t, None, None, None)["restored"].float().clamp(0.0, 1.0)
                    raw_mse = (noisy_t.float() - clean_t).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
                    sfp_mse = (sfp - clean_t).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
                    raw_psnr = 10.0 * torch.log10(1.0 / raw_mse)
                    sfp_psnr = 10.0 * torch.log10(1.0 / sfp_mse)
                    raw_ssim = ssim_per_sample(noisy_t.float(), clean_t)
                    sfp_ssim = ssim_per_sample(sfp, clean_t)
                    for index, frame in enumerate(frames):
                        key = (sequence, frame)
                        is_ref = frame % 10 == 0
                        if is_ref:
                            hybrid_psnr, hybrid_mse, hybrid_ssim = np.inf, 0.0, 1.0
                            hybrid_source = "GT_reference"
                            sfp_key_total[name] += 1
                            if np.array_equal(
                                (sfp[index, 0].mul(255).round().byte().cpu().numpy()),
                                clean_u8[index],
                            ):
                                sfp_key_matches[name] += 1
                        else:
                            dump = hybrid[name][key]
                            hybrid_psnr = float(dump["psnr"])
                            hybrid_mse = float((float(dump["rmse_255"]) / 255.0) ** 2)
                            hybrid_ssim = float(dump["ssim"])
                            hybrid_source = "PRAF-S"
                        rows_out.append({
                            "condition": name,
                            "attenuation_db": condition["A"],
                            "sequence_id": sequence,
                            "frame": frame,
                            "is_reference": bool(is_ref),
                            "raw_psnr": float(raw_psnr[index]),
                            "raw_mse": float(raw_mse[index]),
                            "raw_ssim": float(raw_ssim[index]),
                            "sfp_psnr": float(sfp_psnr[index]),
                            "sfp_mse": float(sfp_mse[index]),
                            "sfp_ssim": float(sfp_ssim[index]),
                            "hybrid_psnr": hybrid_psnr,
                            "hybrid_mse": hybrid_mse,
                            "hybrid_ssim": hybrid_ssim,
                            "hybrid_source": hybrid_source,
                            "ideal_psnr": np.inf,
                            "ideal_mse": 0.0,
                            "ideal_ssim": 1.0,
                        })
        del model
        torch.cuda.empty_cache()
        print(f"[sfp] {name} done ({time.perf_counter() - started:.1f}s)", flush=True)

    # consistency: dump PSNR vs MSE-derived PSNR
    dump_gap = max(abs(row["hybrid_psnr"] - (-10.0 * np.log10(row["hybrid_mse"])))
                   for row in rows_out if row["hybrid_source"] == "PRAF-S")
    if dump_gap > 0.05:
        raise ValueError(f"PRAF dump PSNR/MSE inconsistency: {dump_gap}")

    # ---------------- aggregate metrics ----------------
    methods = ["raw", "sfp", "hybrid", "ideal"]
    per_condition = []
    aggregates = {}
    for condition in CONDITIONS:
        name = condition["name"]
        rows = [row for row in rows_out if row["condition"] == name]
        aggregates[name] = {}
        for method in methods:
            for scope in ("full", "simulated"):
                item = aggregate(rows, method, scope)
                aggregates[name][f"{method}/{scope}"] = item
                per_condition.append({
                    "condition": name,
                    "attenuation_db": condition["A"],
                    "method": method,
                    "scope": scope,
                    "n": item["n"],
                    "lossless_frames": item["lossless_frames"],
                    "ssim": item["ssim"],
                    "mse": item["mse"],
                    "pooled_psnr": "inf" if item["pooled_psnr_is_infinite"] else item["pooled_psnr"],
                    "mean_frame_psnr_finite": item["mean_frame_psnr_finite"],
                    "q25": item["q25"],
                    "q30": item["q30"],
                })
    write_csv(out / "per_condition.csv", per_condition)

    # historical non-reference identity check
    sim_rows = [row for row in rows_out if not row["is_reference"]]
    history = {
        "raw_psnr": float(np.mean([row["raw_psnr"] for row in sim_rows])),
        "sfp_psnr": float(np.mean([row["sfp_psnr"] for row in sim_rows])),
        "hybrid_psnr": float(np.mean([row["hybrid_psnr"] for row in sim_rows])),
        "hybrid_q25": float(np.mean([(row["hybrid_psnr"] >= 25.0) and (row["hybrid_ssim"] >= 0.90)
                                     for row in sim_rows])),
        "paired_gain": float(np.mean([row["hybrid_psnr"] - row["sfp_psnr"] for row in sim_rows])),
    }
    history_ref = {"raw_psnr": 21.507, "sfp_psnr": 29.616, "hybrid_psnr": 31.352,
                   "hybrid_q25": 0.7781, "paired_gain": 1.736020}
    history_diff = {key: round(history[key] - history_ref[key], 6) for key in history}
    if max(abs(value) for value in history_diff.values()) > 0.01:
        raise ValueError(f"historical non-reference check failed: {history_diff}")

    # per-scene table (189 rows)
    per_scene = []
    for condition in CONDITIONS:
        name = condition["name"]
        for sequence in TEST_SEQUENCES:
            full = [row for row in rows_out
                    if row["condition"] == name and row["sequence_id"] == sequence]
            sim = [row for row in full if not row["is_reference"]]
            record = {"condition": name, "attenuation_db": condition["A"],
                      "sequence_id": sequence, "full_frames": len(full),
                      "simulated_frames": len(sim)}
            for method in methods:
                for scope, subset in (("full", full), ("sim", sim)):
                    psnr = [row[f"{method}_psnr"] for row in subset]
                    mse = [row[f"{method}_mse"] for row in subset]
                    ssim = [row[f"{method}_ssim"] for row in subset]
                    record[f"{method}_ssim_{scope}"] = round(float(np.mean(ssim)), 6)
                    record[f"{method}_mse_{scope}"] = round(float(np.mean(mse)), 9)
                    record[f"{method}_q25_{scope}"] = round(float(np.mean([
                        (value >= 25.0 or value == np.inf) and row[f"{method}_ssim"] >= 0.90
                        for value, row in zip(psnr, subset)
                    ])), 6)
            per_scene.append(record)
    write_csv(out / "per_scene.csv", per_scene)

    # per-frame table
    frame_rows = []
    for row in rows_out:
        item = dict(row)
        for method in methods:
            item[f"{method}_psnr"] = "inf" if np.isinf(row[f"{method}_psnr"]) else round(row[f"{method}_psnr"], 6)
            item[f"{method}_mse"] = round(row[f"{method}_mse"], 9)
            item[f"{method}_ssim"] = round(row[f"{method}_ssim"], 6)
        frame_rows.append(item)
    write_csv(out / "frames_full.csv", frame_rows)

    # payload (uncompressed 8-bit grayscale)
    frame_bytes = 320 * 180 * 8 // 8
    payload_rows = []
    for condition in CONDITIONS:
        name = condition["name"]
        n_total, n_ref, n_analog = 2700, 270, 2430
        hybrid_bytes = n_ref * frame_bytes
        ideal_bytes = n_total * frame_bytes
        payload_rows.append({
            "condition": name,
            "attenuation_db": condition["A"],
            "n_total": n_total,
            "n_reference": n_ref,
            "n_analog": n_analog,
            "frame_bytes": frame_bytes,
            "pure_analog_digital_bytes": 0,
            "analog_sfp_digital_bytes": 0,
            "hybrid_digital_bytes": hybrid_bytes,
            "ideal_digital_bytes": ideal_bytes,
            "payload_reduction_vs_ideal": round(1.0 - hybrid_bytes / ideal_bytes, 4),
            "per100_hybrid_kib": round(10 * frame_bytes / 1024, 2),
            "per100_ideal_kib": round(100 * frame_bytes / 1024, 2),
        })
    write_csv(out / "payload.csv", payload_rows)

    # source hashes (unique cache arrays, checkpoints, dumps, metadata)
    source_hashes = {}
    cache_paths = set()
    for condition in CONDITIONS:
        cache_paths.add(condition["cache"] + "/clean.npy")
        cache_paths.add(condition["cache"] + f"/noisy/{condition['name']}.npy")
    for path in sorted(cache_paths):
        source_hashes[path] = sha256(ROOT / path)
    for condition in CONDITIONS:
        dump = PRAF_RUN + f"/test_{condition['key']}.samples.jsonl"
        source_hashes[dump] = sha256(ROOT / dump)
    for split in ("train", "val", "test"):
        path = f"data/metaiot_received_dataset/metadata/{split}.jsonl"
        source_hashes[path] = sha256(ROOT / path)

    # ---------------- summary ----------------
    summary = {
        "task": "system-baselines-wired7",
        "baseline_commit": "7faa8d72e9976111849199f542a307a4c2e03afc",
        "scope": "offline splice of the same successful test captures; not a digital "
                 "PHY measurement; Ideal Digital is an assumption, not a measured link",
        "conditions": [c["name"] for c in CONDITIONS],
        "attenuation_db": A_VALUES,
        "counts": {"full_per_condition": 2700, "reference_per_condition": 270,
                   "simulated_per_condition": 2430, "full_total": 18900,
                   "simulated_total": 17010, "scenes": 27},
        "systems": {
            "pure_analog": "raw noisy frame at every instant",
            "analog_sfp": "NAFNet from the real noisy frame only, all 2700 frames; "
                          "including reference positions; no GT input",
            "hybrid": "GT at true digital-reference positions; final no-FiLM PRAF-S "
                      "dump at the other 2430 positions",
            "ideal_digital": "GT at every position (lossless upper bound)",
        },
        "aggregates": aggregates,
        "historical_nonreference": {"computed": {k: round(v, 6) for k, v in history.items()},
                                     "reference": history_ref, "diff": history_diff},
        "checkpoint_sha256": checkpoint_hashes,
        "source_sha256": source_hashes,
        "restored_cache_audit": restored_audit,
        "sfp_key_exact_gt_matches": {name: {"matches": sfp_key_matches[name],
                                            "total": sfp_key_total[name],
                                            "fraction": round(sfp_key_matches[name] /
                                                              max(sfp_key_total[name], 1), 4)}
                                     for name in sfp_key_total},
        "dump_psnr_mse_max_gap": round(dump_gap, 6),
        "payload_definition": "uncompressed 8-bit grayscale digital payload only; no "
                              "compression, PHY rate, PER, retransmission, power or "
                              "delivery claims",
        "figures": [],
        "w_s4": "deferred (optional P1 interpolation-only baseline)",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    # ---------------- figures ----------------
    plt = style.setup()
    rows_by = {c["name"]: [row for row in rows_out if row["condition"] == c["name"]]
               for c in CONDITIONS}
    colors = {"raw": "#586779", "sfp": "#087E83", "hybrid": "#7052A0", "ideal": "#000000"}
    markers = {"raw": "s", "sfp": "^", "hybrid": "o", "ideal": "D"}
    labels = {"raw": "Pure Analog", "sfp": "Analog + SFP", "hybrid": "Hybrid (PRAF-S)",
              "ideal": "Ideal Digital (GT)"}
    linestyles = {"raw": (0, (4, 2)), "sfp": (0, (4, 2)), "hybrid": "-", "ideal": (0, (1, 2))}

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.7), constrained_layout=True)
    panels = [("ssim", "SSIM", "(a) Full-video SSIM", (0.0, 1.02)),
              ("mse", "Mean MSE", "(b) Full-video mean MSE", None),
              ("q25", "Q25 (%)", "(c) Full-video joint Q25", (0, 105))]
    for ax, (field, ylabel, title, ylim) in zip(axes, panels):
        for method in ("raw", "sfp", "hybrid", "ideal"):
            values = []
            for condition in CONDITIONS:
                item = aggregates[condition["name"]][f"{method}/full"]
                if field == "ssim":
                    values.append(item["ssim"])
                elif field == "mse":
                    values.append(item["mse"])
                else:
                    values.append(100.0 * item["q25"])
            ax.plot(A_VALUES, values, color=colors[method], ls=linestyles[method],
                    marker=markers[method], label=labels[method],
                    mfc="none" if method == "ideal" else colors[method],
                    mec=colors[method], mew=0.8, ms=3.8)
        style.axis_attenuation(ax, ylabel, title)
        ax.set_xlim(-4, 74)
        ax.tick_params(axis="x", labelrotation=30, labelsize=6.4)
        if ylim:
            ax.set_ylim(*ylim)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=4,
                   frameon=False, fontsize=6.4)
    outputs = base.save_figure(fig, out, "fig_ws2_full_video_metrics")

    # W-S3 qualitative legend: reuse the four accepted groups, no re-inference
    groups = read_csv(ROOT / "runs/paper_figures_wired7_final_20261210" / "source_data" / "w2r_groups.csv")
    w2_condition_a = {"0dB": 0, "-50dB": 50, "-60dB": 60}
    for row in groups:
        row["A"] = w2_condition_a[row["condition"]]
    fig2, axes2 = plt.subplots(2, 2, figsize=(7.16, 4.9))
    fig2.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.12,
                         wspace=0.02, hspace=0.30)
    for ax, row in zip(axes2.ravel(), groups):
        ax.imshow(plt.imread(ROOT / row["file"]), cmap="gray", vmin=0.0, vmax=1.0,
                  aspect="equal")
        ax.axis("off")
        ax.set_title(f"A={row['A']} dB  {row['pick']}  (condition {row['condition']})  "
                     f"seq {row['sequence_id']}/{row['frame']}", fontsize=6.6, loc="left")
    fig2.text(0.5, 0.955,
              "Pure Analog (input)   |   Analog + SFP   |   Hybrid (PRAF-S)   |   Ideal Digital (GT)",
              ha="center", va="center", fontsize=7.5, fontweight="bold")
    fig2.text(0.005, 0.01,
              "Non-reference target panels. Columns are input / SFP / PRAF-S / clean; at the true "
              "digital-reference positions Hybrid uses GT, not PRAF-S. These are offline ideal-digital "
              "comparisons, not actual digital decode results.",
              fontsize=5.8, ha="left", va="bottom")
    outputs += base.save_figure(fig2, out, "fig_ws3_qualitative")

    summary["figures"] = outputs
    summary["figure_index"] = "figure_index.csv"
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    # ---------------- audit ----------------
    audit = {
        "task": "system-baselines-wired7",
        "status": "pass",
        "baseline_commit": "7faa8d72e9976111849199f542a307a4c2e03afc",
        "identity": {
            "full": {"n": 18900, "per_condition": 2700, "scenes": 27, "frames_per_scene": 100},
            "simulated": {"n": 17010, "per_condition": 2430, "scenes": 27,
                          "frames_per_scene": 90},
            "reference": {"n": 1890, "per_condition": 270},
            "reference_simulated_disjoint": True,
            "reference_simulated_union_full": True,
            "duplicates": 0,
            "missing": 0,
        },
        "gt_use": {
            "hybrid_reference_positions": "GT by design",
            "ideal_every_position": "GT by definition",
            "analog_sfp": "new NAFNet inference from noisy only; no GT/Keys as input",
            "existing_restored_caches": restored_audit,
        },
        "checkpoint_sha256": checkpoint_hashes,
        "source_sha256": source_hashes,
        "historical_nonreference_diff": history_diff,
        "dump_psnr_mse_max_gap": round(dump_gap, 6),
        "sfp_key_exact_gt_matches": summary["sfp_key_exact_gt_matches"],
        "coverage": {"conditions": A_VALUES, "no_wireless": True, "no_30db": True,
                     "analog_sfp_all_conditions": True},
        "w_s4": "deferred",
    }
    (out / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False),
                                    encoding="utf-8")

    # ---------------- figure index ----------------
    figure_rows = [
        {"figure_id": "W-S2", "new_path": f"{OUT}/fig_ws2_full_video_metrics.pdf",
         "x_label": "Attenuation (dB)", "y_label": "SSIM / mean MSE / Q25 (%)",
         "units": "dimensionless / MSE / %", "coverage": "full 2700 frames per condition",
         "statistic": "full-video means; GT lossless at 0 MSE, 1 SSIM, 100% Q25",
         "source": "summary.json, frames_full.csv",
         "acceptance": "pass: seven numeric attenuation points, no 30 dB, no wireless"},
        {"figure_id": "W-S3", "new_path": f"{OUT}/fig_ws3_qualitative.pdf",
         "x_label": "image columns", "y_label": "image rows", "units": "n/a",
         "coverage": "four accepted qualitative groups",
         "statistic": "Pure Analog / Analog + SFP / Hybrid / Ideal Digital legend",
         "source": "runs/paper_figures_wired7_final_20261210/source_data/w2r_groups.csv",
         "acceptance": "pass: no re-inference, original scene/frame/ROI kept"},
    ]
    base.write_csv(out / "figure_index.csv", list(figure_rows[0].keys()), figure_rows)

    # ---------------- manifest ----------------
    manifest = {
        "task": "system-baselines-wired7",
        "baseline_commit": "7faa8d72e9976111849199f542a307a4c2e03afc",
        "code_commit": base.git_output("rev-parse", "HEAD"),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "condition_mapping": {c["name"]: c["A"] for c in CONDITIONS},
        "excluded": ["wireless", "30 dB (not measured)"],
        "checkpoint_sha256": checkpoint_hashes,
        "source_sha256": source_hashes,
        "environment": base.env_info(),
        "no_training": True,
        "w_s4": "deferred",
        "outputs": sorted({p.name for p in out.iterdir() if p.is_file()}),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                       encoding="utf-8")

    print(f"wrote {out}")


if __name__ == "__main__":
    main()
