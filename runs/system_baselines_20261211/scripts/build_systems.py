r"""A-S1/A-S2: system-level tables on the full test video.

Systems (all on the same 27 x 100 test frames per rate):
    Pure Analog      received frame at every time
    Analog + SFP     teacher-only single-frame prior at every time
    Hybrid (L)       GT at the current-L reference positions, fixed-weight PRAF elsewhere
    Ideal Digital    GT everywhere (exact metrics, no finite PSNR)

Two scopes, kept separate as required:
    full    every frame of the video (reference + analog)
    analog  only the L's non-reference frames (the original paper's target set)

Outputs: data/per_frame.csv, per_scene.csv, per_rate.csv, payload.csv,
         audit.json, summary.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RATES = (100, 200, 300, 400, 500)
LS = (5, 10, 20)
DUMP = {
    5: "runs/paper_figures_20261210/A2/dumps/praf_l5.samples.jsonl",
    10: "runs/analog_burstk6_base64_48k_ssim_v1/test_best_ema.samples.jsonl",
    20: "runs/paper_figures_20261210/A3/dumps/praf_l20.samples.jsonl",
}
Q25_MSE = 10 ** (-2.5)   # PSNR >= 25 dB
Q30_MSE = 10 ** (-3.0)   # PSNR >= 30 dB
SEED = 20261211


def sha(ids) -> str:
    return hashlib.sha256("|".join(f"{s}/{f}/{r}" for s, f, r in sorted(ids)).encode()).hexdigest()[:16]


def psnr_from_mse(mse: float) -> float | None:
    return None if mse <= 0 else 10.0 * np.log10(1.0 / mse)


def aggregate(mse: np.ndarray, ssim: np.ndarray) -> dict:
    mse = np.asarray(mse, dtype=float)
    ssim = np.asarray(ssim, dtype=float)
    mean_mse = float(mse.mean())
    q25 = (mse <= Q25_MSE) & (ssim >= 0.90)
    q30 = (mse <= Q30_MSE) & (ssim >= 0.95)
    finite = mse > 0
    return {
        "n": int(mse.size),
        "mse_mean": round(mean_mse, 8),
        "ssim_mean": round(float(ssim.mean()), 6),
        "pooled_psnr": None if mean_mse <= 0 else round(float(psnr_from_mse(mean_mse)), 4),
        "Q25_pct": round(100 * float(q25.mean()), 3),
        "Q30_pct": round(100 * float(q30.mean()), 3),
        "finite_psnr_mean": None if not finite.any() else round(
            float((10 * np.log10(1 / mse[finite])).mean()), 4),
        "is_lossless": bool(mean_mse <= 0),
    }


def cluster_bootstrap(deltas: dict[str, list[float]]) -> dict:
    scenes = sorted(deltas)
    rng = np.random.default_rng(SEED)
    means = []
    for _ in range(5000):
        picked = rng.choice(len(scenes), len(scenes), replace=True)
        means.append(float(np.concatenate([deltas[scenes[position]] for position in picked]).mean()))
    values = np.concatenate([deltas[s] for s in scenes])
    return {"mean": round(float(values.mean()), 6),
            "ci95": [round(float(np.percentile(means, 2.5)), 6),
                     round(float(np.percentile(means, 97.5)), 6)],
            "scenes": len(scenes), "frames": int(values.size)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="runs/system_baselines_20261211/data")
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--teacher", default="data/paper_figures_revision_20261210/teacher")
    parser.add_argument("--evidence", default="runs/paper_figures_final_20261210/data/a6_evidence.json")
    args = parser.parse_args()
    data = Path(args.data)
    out = Path(args.out) if hasattr(args, "out") else data
    out.mkdir(parents=True, exist_ok=True)

    scenes = [f"{i:03d}" for i in range(243, 270)]
    local_of = {int(scene): index for index, scene in enumerate(scenes)}
    metrics = {rate: np.load(data / f"full_metrics_{rate}.npz") for rate in RATES}

    hybrid = {}
    duplicates = {}
    for L in LS:
        table = {}
        dup = 0
        with Path(DUMP[L]).open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                key = (row["scene"], int(row["frame"]), int(row["rate"]))
                if key in table:
                    dup += 1
                table[key] = {"mse": (float(row["rmse_255"]) / 255.0) ** 2,
                              "ssim": float(row["ssim"])}
        hybrid[L] = table
        duplicates[L] = dup

    # ---------------- audit ----------------
    audit = {"scenes": len(scenes), "frames_per_scene": 100, "rates": list(RATES),
             "scopes": {"full": "all 2700 frames/rate", "analog": "non-reference frames for L"},
             "reference_schedule": {}, "frame_identity": {}, "dump_coverage": {},
             "gt_leak_checks": {}}
    for L in LS:
        n_total = len(scenes) * 100
        n_ref = sum(1 for frame in range(100) if frame % L == 0) * len(scenes)
        audit["reference_schedule"][str(L)] = {
            "frames_per_rate_total": n_total,
            "reference_frames_per_rate": n_ref,
            "analog_targets_per_rate": n_total - n_ref,
            "reference_ratio_pct": round(100 * n_ref / n_total, 2),
            "per_scene_reference": sum(1 for frame in range(100) if frame % L == 0),
        }
        full_ids = {(scene, frame, rate) for scene in scenes for frame in range(100) for rate in RATES}
        ref_ids = {(scene, frame, rate) for scene in scenes for frame in range(100)
                   for rate in RATES if frame % L == 0}
        analog_ids = full_ids - ref_ids
        assert ref_ids | analog_ids == full_ids and not (ref_ids & analog_ids)
        audit["frame_identity"][str(L)] = {
            "full_hash": sha(full_ids), "reference_hash": sha(ref_ids),
            "analog_hash": sha(analog_ids), "reference": len(ref_ids), "analog": len(analog_ids)}
        dump_ids = set(hybrid[L])
        expected = {(scene, frame, rate) for scene in scenes for frame in range(100)
                    for rate in RATES if frame % L != 0}
        audit["dump_coverage"][str(L)] = {
            "dump_frames": len(dump_ids), "expected_analog_frames": len(expected),
            "missing": len(expected - dump_ids), "extra": len(dump_ids - expected),
            "duplicate_rows": duplicates[L],
            "key_frames_in_dump": sum(1 for _, frame, _ in dump_ids if frame % L == 0)}
        last_key = ((100 - 1) // L) * L
        no_future = sum(
            1 for frame in range(100)
            if min(((frame // L) + 1) * L, last_key) <= frame
        )
        audit.setdefault("tail_policy", {})[str(L)] = {
            "frames_per_scene": 100,
            "last_reference_index": last_key,
            "frames_without_future_reference": no_future,
            "policy": "next reference falls back to the last real one (next_valid=0); the "
                      "duplicated slot is never treated as a future reference",
        }
        assert dump_ids == expected, f"L={L} dump does not match the analog target set"

    evidence = json.loads(Path(args.evidence).read_text(encoding="utf-8"))
    audit["gt_leak_checks"] = {
        "teacher_cache": "data/paper_figures_revision_20261210/teacher (audited teacher-only)",
        "evidence_verdict": evidence["sampling_audit"]["verdict"],
        "checkpoint_and_cache_hashes": evidence["hashes"],
        "note": "the shipped data/analog_restored is bit-identical to the independent teacher "
                "cache at sampled frames, so priors/neighbours at Key positions are never GT; "
                "GT enters only through the Hybrid schedule at the current-L references",
        "historical_restored_cache": "audited in the A6 evidence; no rebuild needed",
    }

    # ---------------- per-frame table ----------------
    frame_rows = []
    for rate in RATES:
        npz = metrics[rate]
        for scene in scenes:
            local = local_of[int(scene)]
            for frame in range(100):
                row = {
                    "rate": rate, "scene": scene, "frame": frame,
                    "mse_raw": float(npz["mse_raw"][local, frame]),
                    "ssim_raw": float(npz["ssim_raw"][local, frame]),
                    "mse_sfp": float(npz["mse_sfp"][local, frame]),
                    "ssim_sfp": float(npz["ssim_sfp"][local, frame]),
                }
                for L in LS:
                    if frame % L == 0:
                        row[f"mse_hybrid{L}"] = 0.0
                        row[f"ssim_hybrid{L}"] = 1.0
                        row[f"is_ref{L}"] = 1
                    else:
                        entry = hybrid[L][(scene, frame, rate)]
                        row[f"mse_hybrid{L}"] = entry["mse"]
                        row[f"ssim_hybrid{L}"] = entry["ssim"]
                        row[f"is_ref{L}"] = 0
                frame_rows.append(row)
    with (out / "per_frame.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(frame_rows[0]))
        writer.writeheader()
        writer.writerows(frame_rows)

    # ---------------- aggregates ----------------
    rate_rows, scene_rows, summary = [], [], {"methods": {}, "paired": {}, "definitions": {
        "Q25": "MSE <= 10^-2.5 (PSNR>=25) AND SSIM>=0.90",
        "Q30": "MSE <= 10^-3 (PSNR>=30) AND SSIM>=0.95",
        "pooled_psnr": "10log10(1/mean MSE); null (infinite) for the lossless GT row",
        "finite_psnr_mean": "mean of per-frame PSNR over frames with MSE>0",
        "ci": "27 scenes, scene-cluster bootstrap 5000, seed 20261211",
    }}

    def collect(method: str, L: int | None, scope: str):
        mses, ssims = [], []
        by_scene = defaultdict(lambda: ([], []))
        for row in frame_rows:
            if scope == "analog" and L is not None and row[f"is_ref{L}"] == 1:
                continue
            if method == "raw":
                mse, ssim = row["mse_raw"], row["ssim_raw"]
            elif method == "sfp":
                mse, ssim = row["mse_sfp"], row["ssim_sfp"]
            elif method == "gt":
                mse, ssim = 0.0, 1.0
            else:
                mse, ssim = row[f"mse_hybrid{L}"], row[f"ssim_hybrid{L}"]
            mses.append(mse)
            ssims.append(ssim)
            by_scene[row["scene"]][0].append(mse)
            by_scene[row["scene"]][1].append(ssim)
        return np.array(mses), np.array(ssims), by_scene

    for L in LS:
        for scope in ("full", "analog"):
            for method in ("raw", "sfp", "gt", f"hybrid{L}"):
                label = "hybrid" if method.startswith("hybrid") else method
                mses, ssims, by_scene = collect(
                    "hybrid" if method.startswith("hybrid") else method, L if method.startswith("hybrid") or scope == "analog" else None, scope)
                entry = aggregate(mses, ssims)
                entry.update({"L": L, "scope": scope, "method": label})
                rate_rows.append(entry)
                summary["methods"][f"{label}_L{L}_{scope}"] = entry
                for scene, (smse, sssim) in by_scene.items():
                    scene_rows.append({"L": L, "scope": scope, "method": label, "scene": scene,
                                       "n": len(smse), "mse_mean": float(np.mean(smse)),
                                       "ssim_mean": float(np.mean(sssim)),
                                       "Q25_pct": 100 * float(np.mean(
                                           (np.array(smse) <= Q25_MSE) & (np.array(sssim) >= 0.90))),
                                       "Q30_pct": 100 * float(np.mean(
                                           (np.array(smse) <= Q30_MSE) & (np.array(sssim) >= 0.95)))})

    # paired scene bootstrap, Hybrid - Raw and Hybrid - SFP
    for L in LS:
        for scope in ("full", "analog"):
            _, _, hybrid_scene = collect("hybrid", L, scope)
            for baseline in ("raw", "sfp", "gt"):
                _, _, base_scene = collect(baseline, L, scope)
                d_ssim = {s: [a - b for a, b in zip(hybrid_scene[s][1], base_scene[s][1])]
                          for s in hybrid_scene}
                d_mse = {s: [a - b for a, b in zip(hybrid_scene[s][0], base_scene[s][0])]
                         for s in hybrid_scene}
                summary["paired"][f"hybrid{L}_minus_{baseline}_{scope}"] = {
                    "ssim": cluster_bootstrap(d_ssim), "mse": cluster_bootstrap(d_mse),
                    "note": "GT pair is a reference, its own metric is exact and carries no CI"
                            if baseline == "gt" else "",
                }

    # ---------------- payload ----------------
    payload_rows = []
    frame_kib = 320 * 240 * 8 / 8 / 1024  # 75 KiB
    total_per_rate = len(scenes) * 100
    for L, ratio in ((None, 0), (5, 20), (10, 10), (20, 5), ("gt", 100)):
        if L is None:
            n_ref = 0
        elif L == "gt":
            n_ref = total_per_rate
        else:
            n_ref = sum(1 for f in range(100) if f % L == 0) * len(scenes)
        payload_rows.append({
            "L": L if L is not None else "analog-only",
            "reference_ratio_pct": ratio,
            "digital_frames_per_rate": n_ref,
            "total_frames_per_rate": total_per_rate,
            "payload_per_100_frames_kib": round(n_ref / total_per_rate * 100 * frame_kib, 3),
            "payload_per_frame_kib": round(n_ref / total_per_rate * frame_kib, 4),
            "reduction_vs_full_digital_pct": round(100 * (1 - n_ref / total_per_rate), 2),
        })
    with (out / "payload.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(payload_rows[0]))
        writer.writeheader()
        writer.writerows(payload_rows)

    def write(name, rows):
        with (out / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write("per_rate.csv", rate_rows)
    write("per_scene.csv", scene_rows)

    # per-rate detail (needed by the L=5 x pixel-rate figure)
    detail = []
    for rate in RATES:
        for L in LS:
            for scope in ("full", "analog"):
                for method in ("raw", "sfp", "gt", "hybrid"):
                    mses, ssims = [], []
                    for row in frame_rows:
                        if row["rate"] != rate:
                            continue
                        if scope == "analog" and L is not None and row[f"is_ref{L}"] == 1:
                            continue
                        if method == "raw":
                            mse, ssim = row["mse_raw"], row["ssim_raw"]
                        elif method == "sfp":
                            mse, ssim = row["mse_sfp"], row["ssim_sfp"]
                        elif method == "gt":
                            mse, ssim = 0.0, 1.0
                        else:
                            mse, ssim = row[f"mse_hybrid{L}"], row[f"ssim_hybrid{L}"]
                        mses.append(mse)
                        ssims.append(ssim)
                    entry = aggregate(np.array(mses), np.array(ssims))
                    entry.update({"rate": rate, "L": L, "scope": scope, "method": method})
                    detail.append(entry)
    write("per_rate_detail.csv", detail)
    audit["frame_identity"]["full_video_records"] = len(frame_rows)
    (out / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False),
                                    encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    for name in ("hybrid_L5_full", "hybrid_L10_full", "hybrid_L20_full",
                 "raw_L5_full", "sfp_L5_full", "gt_L5_full"):
        entry = summary["methods"][name]
        print(name, entry["n"], entry["ssim_mean"], entry["pooled_psnr"],
              entry["Q25_pct"], entry["Q30_pct"])


if __name__ == "__main__":
    main()
