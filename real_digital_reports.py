r"""P0-B: assemble per-frame tables and aggregates for the real-digital round.

Inputs (written by real_digital_evaluate.py):
    metrics/allframes_analog_sfp.csv.gz          pure_analog / analog_sfp, all 2700 frames
    metrics/digital_reference_per_frame.csv.gz   pure_digital_measured, 7 conditions
    metrics/_hybrid_nonref_rows.csv.gz           hybrid_measured / hybrid_ideal non-ref frames

Outputs in runs/real_digital_reference_20261218/:
    per_frame.csv.gz    long format: ref, L, scene, frame, is_reference, arm, psnr, ssim, mse, mae, q25, q30
    per_scene.csv       per (ref, L, arm, scene) aggregates
    per_condition.csv   per (ref, L, arm) aggregates (the six-arm configuration table)
    full_video.csv      full-video (2700 frames) aggregates of the six arms
    common_targets.csv  common target set C = frames with frame % 5 != 0 (2160 frames) per config
    paired_ci.csv       27-scene paired bootstrap CIs (5000 draws, seed 20261213)
"""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from real_digital_spec import CONDITIONS, RUN, SCENES

COND = {name: (rate, att) for name, rate, att in CONDITIONS}
ARMS = ["pure_analog", "analog_sfp", "pure_digital_measured",
        "hybrid_measured", "hybrid_ideal", "ideal_digital"]
MAIN_REF = "digital_3Mbps_90dB"


def read_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def fnum(text: str) -> float:
    return float("nan") if text == "" else float(text)


def main() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    analog = read_gz(RUN / "metrics" / "allframes_analog_sfp.csv.gz")
    analog_map = {(r["arm"], r["scene"], int(r["frame"])): r for r in analog}
    digital = read_gz(RUN / "metrics" / "digital_reference_per_frame.csv.gz")
    digital_map = {(r["ref_condition"], r["scene"], int(r["frame"])): r for r in digital}
    hybrid = read_gz(RUN / "metrics" / "_hybrid_nonref_rows.csv.gz")
    hybrid_map = {(r["ref_condition"], int(r["L"]), r["arm"], r["scene"], int(r["frame"])): r
                  for r in hybrid}
    jobs = sorted({(r["ref_condition"], int(r["L"])) for r in hybrid},
                  key=lambda item: (item[0] != MAIN_REF, item[1], item[0]))
    print("jobs:", jobs, "hybrid rows:", len(hybrid))

    rows = []
    for ref_name, gop in jobs:
        rate, att = COND[ref_name]
        for local, scene in enumerate(SCENES):
            scene_name = f"{scene:03d}"
            for frame in range(100):
                is_ref = (frame % gop == 0)
                for arm in ARMS:
                    if arm in ("pure_analog", "analog_sfp"):
                        source = analog_map[(arm, scene_name, frame)]
                        values = (float(source["psnr"]), float(source["ssim"]),
                                  float(source["mse"]), float(source["mae"]))
                        inf = False
                    elif arm == "pure_digital_measured":
                        source = digital_map[(ref_name, scene_name, frame)]
                        values = (float(source["psnr"]), float(source["ssim"]),
                                  float(source["mse"]), float(source["mae"]))
                        inf = False
                    elif arm == "ideal_digital":
                        values = (float("inf"), 1.0, 0.0, 0.0)
                        inf = True
                    elif arm == "hybrid_measured":
                        if is_ref:
                            source = digital_map[(ref_name, scene_name, frame)]
                            values = (float(source["psnr"]), float(source["ssim"]),
                                      float(source["mse"]), float(source["mae"]))
                            inf = False
                        else:
                            source = hybrid_map[(ref_name, gop, "hybrid_measured", scene_name, frame)]
                            values = (float(source["psnr"]), float(source["ssim"]),
                                      float(source["mse"]), float(source["mae"]))
                            inf = False
                    else:  # hybrid_ideal
                        if is_ref:
                            values = (float("inf"), 1.0, 0.0, 0.0)
                            inf = True
                        else:
                            source = hybrid_map[(ref_name, gop, "hybrid_ideal", scene_name, frame)]
                            values = (float(source["psnr"]), float(source["ssim"]),
                                      float(source["mse"]), float(source["mae"]))
                            inf = False
                    psnr, ssim, mse, mae = values
                    q25 = 1 if inf else int(psnr >= 25 and ssim >= 0.90)
                    q30 = 1 if inf else int(psnr >= 30 and ssim >= 0.95)
                    rows.append({
                        "ref_condition": ref_name, "ref_rate_mbps": rate, "ref_attenuation_db": att,
                        "L": gop, "scene": scene_name, "frame": frame,
                        "is_reference": int(is_ref), "arm": arm,
                        "psnr": "" if inf else f"{psnr:.6f}", "psnr_infinite": int(inf),
                        "ssim": f"{ssim:.6f}", "mse": f"{mse:.10f}", "mae": f"{mae:.6f}",
                        "q25": q25, "q30": q30,
                    })
    fields = ["ref_condition", "ref_rate_mbps", "ref_attenuation_db", "L", "scene", "frame",
              "is_reference", "arm", "psnr", "psnr_infinite", "ssim", "mse", "mae", "q25", "q30"]
    with gzip.open(RUN / "per_frame.csv.gz", "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("per_frame rows", len(rows))

    # ---------- aggregates ---------------------------------------------------
    def stats(group: list[dict]) -> dict:
        n = len(group)
        n_inf = sum(int(r["psnr_infinite"]) for r in group)
        finite = [float(r["psnr"]) for r in group if not int(r["psnr_infinite"])]
        ssim = np.array([float(r["ssim"]) for r in group])
        mse = np.array([float(r["mse"]) for r in group])
        mean_mse = float(mse.mean())
        return {
            "frames": n, "n_infinite_psnr": n_inf,
            "psnr_mean_finite": float(np.mean(finite)) if finite else None,
            "ssim_mean_allframes": float(ssim.mean()),
            "mean_mse": mean_mse,
            "pooled_psnr": (float(10 * np.log10(1.0 / mean_mse)) if mean_mse > 0 else None),
            "q25_rate": float(np.mean([r["q25"] for r in group])),
            "q30_rate": float(np.mean([r["q30"] for r in group])),
        }

    def group_by(key_fields):
        groups = defaultdict(list)
        for row in rows:
            groups[tuple(row[key] for key in key_fields)].append(row)
        return groups

    # per scene
    with (RUN / "per_scene.csv").open("w", encoding="utf-8", newline="") as handle:
        keys = ["ref_condition", "L", "arm", "scene"]
        groups = group_by(keys)
        writer = csv.DictWriter(handle, fieldnames=keys + ["frames", "n_infinite_psnr",
                                                             "psnr_mean_finite", "ssim_mean_allframes",
                                                             "mean_mse", "pooled_psnr", "q25_rate", "q30_rate"])
        writer.writeheader()
        for key in sorted(groups):
            row = dict(zip(keys, key))
            row.update(stats(groups[key]))
            writer.writerow(row)
    # per condition / full video
    keys = ["ref_condition", "ref_rate_mbps", "ref_attenuation_db", "L", "arm"]
    groups = group_by(keys)
    out = []
    for key in sorted(groups, key=lambda k: (k[0] != MAIN_REF, k[3], k[4], k[0])):
        row = dict(zip(keys, key))
        row.update(stats(groups[key]))
        out.append(row)
    for name in ("per_condition.csv", "full_video.csv"):
        with (RUN / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(out[0].keys()))
            writer.writeheader()
            writer.writerows(out)
    # common targets C: frame % 5 != 0
    common_rows = [row for row in rows if row["frame"] % 5 != 0]
    groups = defaultdict(list)
    for row in common_rows:
        groups[tuple(row[key] for key in keys)].append(row)
    out = []
    for key in sorted(groups, key=lambda k: (k[0] != MAIN_REF, k[3], k[4], k[0])):
        row = dict(zip(keys, key))
        row.update(stats(groups[key]))
        out.append(row)
    with (RUN / "common_targets.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0].keys()))
        writer.writeheader()
        writer.writerows(out)

    # ---------- paired bootstrap --------------------------------------------
    per = {}
    for row in rows:
        key = (row["ref_condition"], int(row["L"]), row["arm"], row["scene"], int(row["frame"]))
        per[key] = row

    def per_scene_diff(ref_name, gop, arm_a, arm_b, subset):
        diffs = {}
        for scene in SCENES:
            scene_name = f"{scene:03d}"
            values = []
            for frame in range(100):
                if subset == "nonref" and frame % gop == 0:
                    continue
                if subset == "common_C" and frame % 5 == 0:
                    continue
                a = per.get((ref_name, gop, arm_a, scene_name, frame))
                b = per.get((ref_name, gop, arm_b, scene_name, frame))
                if a is None or b is None:
                    continue
                if int(a["psnr_infinite"]) or int(b["psnr_infinite"]):
                    continue
                values.append(float(a["psnr"]) - float(b["psnr"]))
            if values:
                diffs[scene_name] = float(np.mean(values))
        return diffs

    rng = np.random.default_rng(20261213)
    paired_rows = []
    def add_comparison(ref_name, gop, arm_a, arm_b, subset):
        diffs = per_scene_diff(ref_name, gop, arm_a, arm_b, subset)
        if not diffs:
            return
        values = np.array(list(diffs.values()))
        n = len(values)
        draws = []
        for _ in range(5000):
            idx = rng.integers(0, n, n)
            draws.append(values[idx].mean())
        paired_rows.append({
            "ref_condition": ref_name, "L": gop, "subset": subset,
            "arm_a": arm_a, "arm_b": arm_b, "comparison": f"{arm_a} - {arm_b}",
            "scenes": n, "frames_per_scene_mean": round(sum(1 for _ in ()) if False else 0),
            "delta_psnr_mean_scene_avg": float(values.mean()),
            "ci95_lo": float(np.percentile(draws, 2.5)),
            "ci95_hi": float(np.percentile(draws, 97.5)),
            "win_rate_scenes": float((values > 0).mean()),
        })

    for ref_name, gop in jobs:
        for subset in ("nonref", "all"):
            for a, b in (("hybrid_measured", "hybrid_ideal"),
                         ("hybrid_measured", "analog_sfp"),
                         ("hybrid_measured", "pure_analog"),
                         ("hybrid_measured", "pure_digital_measured"),
                         ("hybrid_ideal", "analog_sfp"),
                         ("hybrid_ideal", "hybrid_measured")):
                add_comparison(ref_name, gop, a, b, subset)
        add_comparison(ref_name, gop, "hybrid_measured", "hybrid_ideal", "common_C")

    def cross_L(l_a, l_b, arm):
        diffs = {}
        for scene in SCENES:
            scene_name = f"{scene:03d}"
            values = []
            for frame in range(100):
                if frame % 5 == 0:
                    continue
                a = per.get((MAIN_REF, l_a, arm, scene_name, frame))
                b = per.get((MAIN_REF, l_b, arm, scene_name, frame))
                if a is None or b is None:
                    continue
                if int(a["psnr_infinite"]) or int(b["psnr_infinite"]):
                    continue
                values.append(float(a["psnr"]) - float(b["psnr"]))
            if values:
                diffs[scene_name] = float(np.mean(values))
        values = np.array(list(diffs.values()))
        n = len(values)
        draws = np.array([values[rng.integers(0, n, n)].mean() for _ in range(5000)])
        return {
            "ref_condition": MAIN_REF, "L": f"{l_a}-{l_b}", "subset": "common_C",
            "arm_a": f"{arm}_L{l_a}", "arm_b": f"{arm}_L{l_b}",
            "comparison": f"{arm} L{l_a} - L{l_b}", "scenes": n,
            "delta_psnr_mean_scene_avg": float(values.mean()),
            "ci95_lo": float(np.percentile(draws, 2.5)), "ci95_hi": float(np.percentile(draws, 97.5)),
            "win_rate_scenes": float((values > 0).mean()),
        }

    for l_a, l_b in ((5, 10), (10, 20), (5, 20)):
        for arm in ("hybrid_measured", "hybrid_ideal"):
            paired_rows.append(cross_L(l_a, l_b, arm))
    paired_fields = ["ref_condition", "L", "subset", "arm_a", "arm_b", "comparison", "scenes",
                     "delta_psnr_mean_scene_avg", "ci95_lo", "ci95_hi", "win_rate_scenes"]
    for row in paired_rows:
        row.pop("frames_per_scene_mean", None)
    with (RUN / "paired_ci.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=paired_fields)
        writer.writeheader()
        writer.writerows(paired_rows)
    print("wrote aggregates; paired rows", len(paired_rows))


if __name__ == "__main__":
    main()
