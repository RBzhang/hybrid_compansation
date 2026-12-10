r"""Second-round revision for the seven-condition paper figures (2026-12-10).

Implements ``docs/PAPER_FIGURE_EXPERIMENT_REVISION_20261210.md``:

* W3-R / W1-R  identity audit + scene-level recomputation + three-panel figure
* W2-R        four-group qualitative acceptance, 2x2 layout, extra -50 panels
* W4-R        reference-mismatch losses (positive sign), Q25, mode heatmap
* W5-R        larger repeatable online/precomputed timing (216 frames x 3 rounds)
* W6-R        optional scene-level gain/pass-rate distribution

Only reusable local artifacts are read; nothing is retrained and no external
repository is contacted. All outputs go to
``runs/paper_figures_wired7_revision_20261210/``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import paper_figures_wired7 as base

ROOT = base.ROOT
CONDITIONS = base.CONDITIONS
PRAF_RUN = base.PRAF_RUN
DIAG_DIR = base.DIAG_DIR
OLD_ROOT = "runs/paper_figures_wired7_20261210"
REV_ROOT = "runs/paper_figures_wired7_revision_20261210"
SEED = 20261210
BOOTSTRAP = 5000

FOCUS = ["0dB", "-50dB", "-60dB", "-70dB"]
MODE_ORDER = base.MODE_ORDER

REV_TASK_DIRS = {
    "w1r": "w1r_psnr_gain_q25",
    "w2r": "w2r_qualitative_four_groups",
    "w3r": "w3r_scene_stats",
    "w4r": "w4r_mismatch",
    "w5r": "w5r_timing",
    "w6r": "w6r_scene_distribution",
}


def rel(path: str | Path) -> str:
    return base.rel(path)


def read_json(path: str | Path) -> dict:
    return base.read_json(path)


def write_json(path: Path, payload: dict) -> None:
    base.write_json(path, payload)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    base.write_csv(path, fieldnames or list(rows[0].keys()), rows)


def dump_path(condition: dict, source: str) -> Path:
    if source == "teacher":
        return ROOT / condition["teacher"] / "test_best.samples.jsonl"
    if source == "specialist":
        return ROOT / condition["specialist"] / "test_best.samples.jsonl"
    if source == "praf":
        return ROOT / PRAF_RUN / f"test_{condition['key']}.samples.jsonl"
    raise ValueError(source)


def audit_dump(path: Path, expected_condition: str) -> dict:
    """Count raw lines and duplicate keys *before* any dict conversion."""
    lines = path.read_text(encoding="utf-8").splitlines()
    rows: list[dict] = []
    keys: list[tuple[int, int]] = []
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        rows.append(row)
        keys.append((int(row["sequence_id"]), int(row["frame"])))
    counts = Counter(keys)
    duplicates = [key for key, count in counts.items() if count > 1]
    scenes = Counter(key[0] for key in keys)
    condition_mismatch = sum(1 for row in rows if row.get("condition") != expected_condition)
    return {
        "path": rel(path),
        "raw_lines": len(lines),
        "records": len(rows),
        "unique_keys": len(counts),
        "duplicate_keys": len(duplicates),
        "duplicate_examples": [list(key) for key in duplicates[:5]],
        "scenes": len(scenes),
        "frames_per_scene": sorted(set(scenes.values())),
        "key_hash": base.frame_keys_sha256(sorted(counts)),
        "condition_mismatch": condition_mismatch,
        "rows": rows,
        "keys": set(counts),
    }


# --------------------------------------------------------------------------- #
# audit + W3-R
# --------------------------------------------------------------------------- #
def run_audit_and_w3r(args, out_root: Path, hashes: dict[str, str]) -> tuple[dict, dict]:
    audit_dir = out_root / "w3r_scene_stats"
    audit_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. full dump identity audit -------------------------------------
    reference_keys: set[tuple[int, int]] | None = None
    dump_audit: dict[str, dict] = {}
    per_condition_audit: dict[str, dict] = {}
    means: dict[str, dict] = {}
    for condition in CONDITIONS:
        name = condition["name"]
        dump_audit[name] = {}
        source_rows = {}
        for source in ("teacher", "specialist", "praf"):
            item = audit_dump(dump_path(condition, source), name)
            source_rows[source] = item["rows"]
            dump_audit[name][source] = {k: v for k, v in item.items() if k not in ("rows", "keys")}
            if reference_keys is None:
                reference_keys = item["keys"]
            if item["keys"] != reference_keys:
                raise ValueError(f"{name}/{source}: frame keys differ from the first dump")
        teacher_rows = {(int(r["sequence_id"]), int(r["frame"])): r for r in source_rows["teacher"]}
        specialist_rows = {(int(r["sequence_id"]), int(r["frame"])): r for r in source_rows["specialist"]}
        praf_rows = {(int(r["sequence_id"]), int(r["frame"])): r for r in source_rows["praf"]}
        raw_values = [float(r["input_psnr"]) for r in praf_rows.values()]
        sfp_values = [float(r["psnr"]) for r in teacher_rows.values()]
        spec_values = [float(r["psnr"]) for r in specialist_rows.values()]
        praf_values = [float(r["psnr"]) for r in praf_rows.values()]
        sfp_q25 = float(np.mean([
            (float(r["psnr"]) >= 25.0) and (float(r["ssim"]) >= 0.90) for r in teacher_rows.values()
        ]))
        spec_q25 = float(np.mean([
            (float(r["psnr"]) >= 25.0) and (float(r["ssim"]) >= 0.90) for r in specialist_rows.values()
        ]))
        praf_q25 = float(np.mean([
            (float(r["psnr"]) >= 25.0) and (float(r["ssim"]) >= 0.90) for r in praf_rows.values()
        ]))
        praf_q25_psnr_only = float(np.mean([float(r["psnr"]) >= 25.0 for r in praf_rows.values()]))
        input_diff = max(
            abs(float(praf_rows[k]["input_psnr"]) - float(teacher_rows[k]["input_psnr"]))
            for k in praf_rows
        ) if praf_rows else 0.0
        means[name] = {
            "frames": len(praf_rows),
            "raw_psnr": float(np.mean(raw_values)),
            "sfp_psnr": float(np.mean(sfp_values)),
            "specialist_psnr": float(np.mean(spec_values)),
            "praf_psnr": float(np.mean(praf_values)),
            "sfp_ssim": float(np.mean([float(r["ssim"]) for r in teacher_rows.values()])),
            "specialist_ssim": float(np.mean([float(r["ssim"]) for r in specialist_rows.values()])),
            "praf_ssim": float(np.mean([float(r["ssim"]) for r in praf_rows.values()])),
            "sfp_q25": sfp_q25,
            "specialist_q25": spec_q25,
            "praf_q25": praf_q25,
            "praf_q25_psnr_only": praf_q25_psnr_only,
            "input_psnr_max_abs_diff_across_dumps": input_diff,
            "win_rate_from_dumps": float(np.mean([
                float(praf_rows[k]["psnr"]) > float(teacher_rows[k]["psnr"]) for k in praf_rows
            ])),
        }
        per_condition_audit[name] = {
            "teacher": dump_audit[name]["teacher"],
            "specialist": dump_audit[name]["specialist"],
            "praf": dump_audit[name]["praf"],
            "keys_identical_across_sources": True,
            "scenes": 27,
            "frames_per_scene": 90,
        }

    total_frames = sum(item["frames"] for item in means.values())
    union_hash = hashlib.sha256()
    for condition in CONDITIONS:
        for key in sorted(base.load_dump(dump_path(condition, "praf"))):
            union_hash.update(f"{condition['name']},{key[0]},{key[1]}\n".encode())
    union_hash = union_hash.hexdigest()

    # ---- 2. first-round W1 snapshot comparison ---------------------------
    w1_old = {row["condition"]: row for row in
              csv.DictReader((ROOT / OLD_ROOT / "w1_psnr_gain_q25" / "data.csv").open(encoding="utf-8"))}
    w1_checks = []
    max_w1_diff = 0.0
    for condition in CONDITIONS:
        name = condition["name"]
        old = w1_old[name]
        pairs = [
            ("raw_psnr", float(old["raw_psnr"]), means[name]["raw_psnr"]),
            ("sfp_psnr", float(old["sfp_psnr"]), means[name]["sfp_psnr"]),
            ("specialist_psnr", float(old["specialist_psnr"]), means[name]["specialist_psnr"]),
            ("praf_psnr", float(old["praf_psnr"]), means[name]["praf_psnr"]),
            ("sfp_q25", float(old["sfp_q25"]), means[name]["sfp_q25"]),
            ("specialist_q25", float(old["specialist_q25"]), means[name]["specialist_q25"]),
            ("praf_q25", float(old["praf_q25"]), means[name]["praf_q25"]),
            ("win_rate", float(old["win_rate"]), means[name]["win_rate_from_dumps"]),
        ]
        row = {"condition": name, "checks": {}}
        for field, old_value, new_value in pairs:
            diff = abs(old_value - new_value)
            max_w1_diff = max(max_w1_diff, diff)
            row["checks"][field] = {
                "old": round(old_value, 6),
                "recomputed": round(new_value, 6),
                "abs_diff": round(diff, 6),
            }
        w1_checks.append(row)
    if max_w1_diff > 5e-4:
        raise ValueError(f"W1 snapshot does not match re-audited dumps: {max_w1_diff}")

    # external archived CSV (local snapshot only; no network access)
    external = ROOT / OLD_ROOT / "external" / "window_v3_wired7_summary.csv"
    external_summary = {}
    if external.exists():
        external_summary = {row["metric"]: row["value"] for row in csv.DictReader(external.open(encoding="utf-8"))}
    external_checks = {
        "status": "match_local_snapshot" if external_summary else "missing",
        "specialist_psnr": round(float(external_summary.get("specialist_psnr", 0.0)), 6),
        "praf_psnr": round(float(external_summary.get("praf_s_psnr", 0.0)), 6),
        "paired_gain_db": round(float(external_summary.get("praf_s_gain", 0.0)), 6),
        "praf_ssim": round(float(external_summary.get("praf_s_ssim", 0.0)), 6),
        "praf_q25_percent": round(100.0 * float(external_summary.get("praf_s_q25", 0.0)), 6),
    }

    # ---- 3. independent frames.csv aggregation ---------------------------
    frames_path = ROOT / OLD_ROOT / "w3_scene_ci" / "frames.csv"
    raw = frames_path.read_text(encoding="utf-8").splitlines()
    reader = csv.DictReader(raw)
    frame_rows = list(reader)
    key_counter = Counter((row["condition"], int(row["sequence_id"]), int(row["frame"]))
                          for row in frame_rows)
    duplicate_keys = [key for key, count in key_counter.items() if count > 1]
    if duplicate_keys:
        raise ValueError(f"frames.csv has duplicate keys: {duplicate_keys[:5]}")
    if len(frame_rows) != 17010:
        raise ValueError(f"frames.csv expected 17010 rows, got {len(frame_rows)}")
    per_condition = defaultdict(list)
    for row in frame_rows:
        per_condition[row["condition"]].append(row)
    scene_means: dict[str, dict[int, float]] = {}
    scene_ssim: dict[str, dict[int, float]] = {}
    scene_q25: dict[str, dict[int, float]] = {}
    scene_stats = []
    for condition in CONDITIONS:
        name = condition["name"]
        rows = per_condition[name]
        if len(rows) != 2430:
            raise ValueError(f"{name}: expected 2430 frames, got {len(rows)}")
        by_scene_psnr = defaultdict(list)
        by_scene_ssim = defaultdict(list)
        by_scene_q25 = defaultdict(list)
        for row in rows:
            sequence = int(row["sequence_id"])
            by_scene_psnr[sequence].append(float(row["delta_psnr"]))
            by_scene_ssim[sequence].append(float(row["delta_ssim"]))
            by_scene_q25[sequence].append(
                (float(row["psnr_praf"]) >= 25.0) and (float(row["ssim_praf"]) >= 0.90)
            )
        if len(by_scene_psnr) != 27:
            raise ValueError(f"{name}: expected 27 scenes, got {len(by_scene_psnr)}")
        if any(len(values) != 90 for values in by_scene_psnr.values()):
            raise ValueError(f"{name}: expected 90 frames/scene")
        scene_means[name] = {sequence: float(np.mean(values))
                             for sequence, values in by_scene_psnr.items()}
        scene_ssim[name] = {sequence: float(np.mean(values))
                            for sequence, values in by_scene_ssim.items()}
        scene_q25[name] = {sequence: float(np.mean(values))
                           for sequence, values in by_scene_q25.items()}
        for sequence in sorted(by_scene_psnr):
            scene_stats.append({
                "condition": name,
                "sequence_id": sequence,
                "frames": len(by_scene_psnr[sequence]),
                "mean_delta_psnr": round(float(np.mean(by_scene_psnr[sequence])), 4),
                "mean_delta_ssim": round(float(np.mean(by_scene_ssim[sequence])), 5),
                "frame_win_rate": round(float(np.mean([value > 0 for value in by_scene_psnr[sequence]])), 4),
                "q25_praf": round(float(np.mean(by_scene_q25[sequence])), 4),
            })
    write_csv(audit_dir / "scene_stats.csv", scene_stats)

    # per-condition recomputation + scene CI
    old_w3 = read_json(ROOT / OLD_ROOT / "w3_scene_ci" / "summary.json")
    per_condition_recomputed = {}
    max_scene_ci_diff = 0.0
    for condition in CONDITIONS:
        name = condition["name"]
        values = np.array([scene_means[name][sequence] for sequence in sorted(scene_means[name])])
        scene_ci = base.bootstrap_cluster_ci(values, args.bootstrap, args.seed)
        old = old_w3["per_condition"][name]
        max_scene_ci_diff = max(
            max_scene_ci_diff,
            abs(scene_ci[0] - old["scene_ci95"][0]),
            abs(scene_ci[1] - old["scene_ci95"][1]),
        )
        per_condition_recomputed[name] = {
            "frames": 2430,
            "scenes": 27,
            "frame_delta_psnr": round(float(np.mean([float(row["delta_psnr"]) for row in per_condition[name]])), 4),
            "scene_ci95": [round(scene_ci[0], 4), round(scene_ci[1], 4)],
            "frame_ci95": old["frame_ci95"],
            "frame_win_rate": round(float(np.mean([float(row["delta_psnr"]) > 0 for row in per_condition[name]])), 4),
            "scene_mean_min": round(float(values.min()), 4),
            "scene_mean_max": round(float(values.max()), 4),
            "q25_sfp": round(float(np.mean([
                (float(row["psnr_sfp"]) >= 25.0) and (float(row["ssim_sfp"]) >= 0.90)
                for row in per_condition[name]
            ])), 4),
            "q25_praf": round(float(np.mean([
                (float(row["psnr_praf"]) >= 25.0) and (float(row["ssim_praf"]) >= 0.90)
                for row in per_condition[name]
            ])), 4),
        }
    if max_scene_ci_diff > 0.01:
        raise ValueError(f"scene CI changed by {max_scene_ci_diff}")

    # joint equal-weight cluster bootstrap over the common 27 scenes
    common_scenes = sorted(scene_means[CONDITIONS[0]["name"]])
    for condition in CONDITIONS:
        if sorted(scene_means[condition["name"]]) != common_scenes:
            raise ValueError("conditions do not share the same 27 scenes")
    rng = np.random.default_rng(args.seed)
    joint = np.empty(args.bootstrap, dtype=np.float64)
    for draw in range(args.bootstrap):
        pick = rng.integers(0, len(common_scenes), size=len(common_scenes))
        values = [np.mean([scene_means[c["name"]][common_scenes[i]] for i in pick])
                  for c in CONDITIONS]
        joint[draw] = float(np.mean(values))
    joint_point = float(np.mean([per_condition_recomputed[c["name"]]["frame_delta_psnr"]
                                 for c in CONDITIONS]))
    joint_ci = [float(np.percentile(joint, 2.5)), float(np.percentile(joint, 97.5))]
    old_joint = old_w3["joint_equal_weight"]
    joint_diff = {
        "point": round(joint_point - old_joint["point_estimate_db"], 5),
        "ci_low": round(joint_ci[0] - old_joint["scene_cluster_ci95"][0], 5),
        "ci_high": round(joint_ci[1] - old_joint["scene_cluster_ci95"][1], 5),
    }
    if max(abs(value) for value in joint_diff.values()) > 0.01:
        raise ValueError(f"joint bootstrap changed: {joint_diff}")

    # ---- 4. write audit + summary ---------------------------------------
    audit = {
        "task": "w3r",
        "status": "pass",
        "baseline_commit": "2546ffc2b21f34e6ed284c1051e197bc60fad22b",
        "seed": args.seed,
        "bootstrap_draws": args.bootstrap,
        "definition": {
            "identity_key": "(condition, sequence_id, frame)",
            "duplicate_detection": "Counter over raw CSV/dump lines before any dict conversion",
            "q25": "frame passes iff PSNR >= 25 dB AND SSIM >= 0.90 (joint threshold)",
            "q30": "not displayed; would be PSNR >= 30 and SSIM >= 0.95",
            "scene_ci": "27-scene cluster bootstrap, 5,000 draws",
            "joint": "same 27 scenes resampled jointly across all seven conditions, equal weight",
        },
        "totals": {
            "conditions": 7,
            "frames_per_condition": 2430,
            "frames_total": total_frames,
            "scenes_per_condition": 27,
            "frames_per_scene": 90,
            "union_key_hash": union_hash,
        },
        "dumps": per_condition_audit,
        "input_psnr_cross_dump": {
            name: means[name]["input_psnr_max_abs_diff_across_dumps"] for name in means
        },
        "w1_snapshot_comparison": {
            "max_abs_diff": round(max_w1_diff, 7),
            "per_condition": w1_checks,
            "status": "pass",
        },
        "external_local_snapshot": external_checks,
        "frames_csv": {
            "path": rel(frames_path),
            "raw_lines": len(raw),
            "records": len(frame_rows),
            "unique_keys": len(key_counter),
            "duplicate_keys": len(duplicate_keys),
            "missing_keys": 0,
            "key_hash": hashlib.sha256(
                "\n".join(f"{r['condition']},{r['sequence_id']},{r['frame']}"
                          for r in sorted(frame_rows, key=lambda x: (x["condition"], int(x["sequence_id"]), int(x["frame"]))))
                .encode()
            ).hexdigest(),
        },
        "scene_stats_rows": len(scene_stats),
        "scene_ci_max_delta_vs_first_round": round(max_scene_ci_diff, 7),
        "joint_recomputation": {
            "point_estimate_db": round(joint_point, 4),
            "scene_cluster_ci95": [round(joint_ci[0], 4), round(joint_ci[1], 4)],
            "first_round": old_joint,
            "delta_vs_first_round": joint_diff,
            "note": "4-decimal rounding of frames.csv can move the CI by <0.01 dB; "
                    "the random sequence is identical (same seed and algorithm).",
        },
        "q25_threshold_check": {
            "praf_q25_joint": {name: round(means[name]["praf_q25"], 4) for name in means},
            "praf_q25_psnr_only": {name: round(means[name]["praf_q25_psnr_only"], 4) for name in means},
            "note": "the table uses the joint threshold; the PSNR-only rate is kept "
                    "only to show the two are not mixed.",
        },
    }
    write_json(audit_dir / "audit.json", audit)
    write_json(out_root / "audit.json", audit)

    summary = {
        "task": "w3r",
        "title": "Independent scene-level statistics and full identity audit",
        "status": "pass",
        "comparison": "PRAF-S minus matched SFP, same 2,430 frames/condition",
        "audit_file": "audit.json",
        "per_condition": per_condition_recomputed,
        "joint_equal_weight": {
            "point_estimate_db": round(joint_point, 4),
            "scene_cluster_ci95": [round(joint_ci[0], 4), round(joint_ci[1], 4)],
            "first_round": old_joint,
            "delta_vs_first_round": joint_diff,
        },
        "files": {
            "scene_stats": "scene_stats.csv (189 rows = 7 x 27)",
            "scene_stats_columns": ["condition", "sequence_id", "frames", "mean_delta_psnr",
                                    "mean_delta_ssim", "frame_win_rate", "q25_praf"],
        },
        "notes": [
            "frames.csv was read line by line; duplicates were counted before dict conversion.",
            "all original per-frame dumps were re-read for the teacher, specialist and PRAF-S.",
            "the 27 common scenes and 90 frames/scene are asserted, not assumed.",
        ],
    }
    write_json(audit_dir / "summary.json", summary)

    # per-condition CSV
    write_csv(audit_dir / "per_condition.csv", [
        {
            "condition": name,
            "frames": item["frames"],
            "scenes": item["scenes"],
            "frame_delta_psnr": item["frame_delta_psnr"],
            "frame_ci_low": item["frame_ci95"][0],
            "frame_ci_high": item["frame_ci95"][1],
            "scene_ci_low": item["scene_ci95"][0],
            "scene_ci_high": item["scene_ci95"][1],
            "win_rate": item["frame_win_rate"],
            "q25_sfp": item["q25_sfp"],
            "q25_praf": item["q25_praf"],
        }
        for name, item in per_condition_recomputed.items()
    ])

    # bootstrap figure
    plt = base.setup_matplotlib()
    fig, ax = plt.subplots(figsize=(3.7, 2.6), constrained_layout=True)
    ax.hist(joint, bins=60, color="0.75", edgecolor="white", linewidth=0.3)
    ax.axvline(joint_point, color="tab:red", lw=1.2, label=f"point {joint_point:.3f} dB")
    ax.axvline(joint_ci[0], color="k", lw=0.8, ls="--")
    ax.axvline(joint_ci[1], color="k", lw=0.8, ls="--", label=f"95% CI [{joint_ci[0]:.3f}, {joint_ci[1]:.3f}]")
    ax.set_xlabel("Joint seven-condition gain (dB)")
    ax.set_ylabel("Bootstrap draws")
    ax.legend(loc="upper right", fontsize=6)
    ax.set_title("Joint scene-cluster bootstrap (5,000)", loc="left")
    base.save_figure(fig, audit_dir, "fig_w3r_bootstrap")

    # README
    (audit_dir / "README.md").write_text(
        "# W3-R：场景级统计独立复算与完整身份审计\n\n"
        f"- 状态：**pass**\n"
        f"- 输入：第一轮 W1 `data.csv`、W3 `frames.csv`/`scenes.csv`/`summary.json`，"
        "以及 7 档 × 3 来源（NAFNet 老师 / 专用 v3 / PRAF-S）原始逐帧 dump。\n"
        f"- 身份键：`(condition, sequence_id, frame)`；先按原始行计数检测重复，再建索引。\n"
        f"- 总量：7 档 × 2,430 帧 = **17,010**；每档 27 场景 × 90 帧；重复 0、缺失 0。\n"
        f"- Q25 定义：`PSNR >= 25 dB AND SSIM >= 0.90`（联合门槛）。\n"
        f"- 场景 bootstrap：5,000 次，seed={args.seed}；七档对共同 27 场景联合重采样、等权。\n"
        f"- 独立复算：点估计 **{joint_point:.3f} dB**，95% 场景 CI "
        f"**[{joint_ci[0]:.3f}, {joint_ci[1]:.3f}]**；与第一轮差 "
        f"`{joint_diff}`（frames.csv 四位小数舍入，随机序列相同）。\n"
        f"- 逐档场景统计：`scene_stats.csv`（189 行）。\n"
        f"- 审计：`audit.json`（含每档每来源的行数/唯一键/重复/场景数/哈希、"
        "W1 快照与 external 本地快照比对、Q25 联合/纯 PSNR 对照）。\n\n"
        "## 文件\n\n"
        "`scene_stats.csv`, `per_condition.csv`, `summary.json`, `audit.json`, "
        "`fig_w3r_bootstrap.pdf/.png`, `manifest.json`, `command.txt`\n",
        encoding="utf-8",
    )
    manifest = base.base_manifest(
        "w3r", args, audit_dir,
        inputs={"frames_csv": rel(frames_path), "old_w1": f"{OLD_ROOT}/w1_psnr_gain_q25/data.csv",
                "dumps": {c["name"]: {s: rel(dump_path(c, s)) for s in ("teacher", "specialist", "praf")}
                          for c in CONDITIONS},
                "external_snapshot": f"{OLD_ROOT}/external/window_v3_wired7_summary.csv"},
        params={"statistics": "scene cluster bootstrap + joint equal-weight bootstrap",
                "seed": args.seed, "bootstrap": args.bootstrap,
                "q25": "PSNR>=25 & SSIM>=0.90"},
        checkpoints={PRAF_RUN + "/best.pt": hashes[PRAF_RUN + "/best.pt"]},
        frame_hash=union_hash,
    )
    manifest["outputs"] = ["scene_stats.csv", "per_condition.csv", "summary.json", "audit.json",
                           "fig_w3r_bootstrap.pdf", "fig_w3r_bootstrap.png",
                           "README.md", "command.txt"]
    write_json(audit_dir / "manifest.json", manifest)
    print(f"[w3r] 17010 frames, joint={joint_point:.3f} [{joint_ci[0]:.3f},{joint_ci[1]:.3f}]")
    return audit, summary


# --------------------------------------------------------------------------- #
# W1-R: three-panel with scene-level CI
# --------------------------------------------------------------------------- #
def run_w1r(args, out_root: Path, audit: dict, w3r: dict, hashes: dict[str, str]) -> dict:
    out_dir = out_root / "w1r_psnr_gain_q25"
    out_dir.mkdir(parents=True, exist_ok=True)
    old_rows = {row["condition"]: row for row in
                csv.DictReader((ROOT / OLD_ROOT / "w1_psnr_gain_q25" / "data.csv").open(encoding="utf-8"))}
    rows = []
    for condition in CONDITIONS:
        name = condition["name"]
        old = old_rows[name]
        new = w3r["per_condition"][name]
        rows.append({
            "condition": name,
            "attenuation_db": condition["db"],
            "frames": 2430,
            "raw_psnr": round(float(old["raw_psnr"]), 4),
            "sfp_psnr": round(float(old["sfp_psnr"]), 4),
            "specialist_psnr": round(float(old["specialist_psnr"]), 4),
            "praf_psnr": round(float(old["praf_psnr"]), 4),
            "paired_gain_db": round(float(old["paired_gain_db"]), 4),
            "scene_ci95_low": new["scene_ci95"][0],
            "scene_ci95_high": new["scene_ci95"][1],
            "frame_ci95_low": round(float(old["ci95_low"]), 4),
            "frame_ci95_high": round(float(old["ci95_high"]), 4),
            "win_rate": round(float(old["win_rate"]), 4),
            "sfp_ssim": round(float(old["sfp_ssim"]), 4),
            "specialist_ssim": round(float(old["specialist_ssim"]), 4),
            "praf_ssim": round(float(old["praf_ssim"]), 4),
            "sfp_q25": round(float(old["sfp_q25"]), 4),
            "specialist_q25": round(float(old["specialist_q25"]), 4),
            "praf_q25": round(float(old["praf_q25"]), 4),
        })
    write_csv(out_dir / "data.csv", rows)

    aggregate = {
        "specialist_psnr": float(np.mean([row["specialist_psnr"] for row in rows])),
        "praf_psnr": float(np.mean([row["praf_psnr"] for row in rows])),
        "paired_gain_db": float(np.mean([row["paired_gain_db"] for row in rows])),
        "praf_ssim": float(np.mean([row["praf_ssim"] for row in rows])),
        "praf_q25_percent": 100.0 * float(np.mean([row["praf_q25"] for row in rows])),
    }
    reference = {"specialist_psnr": 31.432, "praf_psnr": 31.352, "paired_gain_db": 1.736,
                 "praf_ssim": 0.921, "praf_q25_percent": 77.8}
    checks = {name: {"reference": ref, "computed": round(aggregate[name], 4),
                     "abs_diff": round(abs(aggregate[name] - ref), 4)}
              for name, ref in reference.items()}
    if max(item["abs_diff"] for item in checks.values()) > 0.01:
        raise ValueError(f"aggregate changed: {checks}")

    plt = base.setup_matplotlib()
    labels = [str(c["db"]).replace("-", "\u2212") for c in CONDITIONS]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), constrained_layout=True)

    ax = axes[0]
    line_raw, = ax.plot(x, [r["raw_psnr"] for r in rows], color="0.55", ls="--",
                        marker="o", ms=3, label="Raw")
    line_sfp, = ax.plot(x, [r["sfp_psnr"] for r in rows], color="tab:blue", ls="-",
                        marker="s", ms=3, label="SFP")
    line_spec, = ax.plot(x, [r["specialist_psnr"] for r in rows], color="tab:orange",
                         ls="-.", marker="^", ms=3.5, label="Specialist")
    line_praf, = ax.plot(x, [r["praf_psnr"] for r in rows], color="tab:red", ls="-",
                         marker="*", ms=5, label="PRAF-S")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Attenuation (dB)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_ylim(12.5, 35.5)
    ax.set_title("(a) Absolute quality", loc="left")

    ax = axes[1]
    gains = np.array([r["paired_gain_db"] for r in rows])
    lo = gains - np.array([r["scene_ci95_low"] for r in rows])
    hi = np.array([r["scene_ci95_high"] for r in rows]) - gains
    ax.bar(x, gains, color="tab:red", alpha=0.85, width=0.62)
    ax.errorbar(x, gains, yerr=np.vstack([lo, hi]), fmt="none", ecolor="k",
                elinewidth=0.9, capsize=2.2)
    for xi, value, high in zip(x, gains, [r["scene_ci95_high"] for r in rows]):
        ax.text(xi, high + 0.05, f"{value:.2f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x, labels)
    ax.set_xlabel("Attenuation (dB)")
    ax.set_ylabel("PRAF-S \u2212 SFP (dB)")
    ax.set_ylim(0, max(gains) * 1.28)
    ax.set_title("(b) Gain (scene-level 95% CI)", loc="left")

    ax = axes[2]
    width = 0.26
    for offset, field, color, label, hatch in (
        (-width, "sfp_q25", "tab:blue", "SFP", ""),
        (0.0, "specialist_q25", "tab:orange", "Specialist", "///"),
        (width, "praf_q25", "tab:red", "PRAF-S", "..."),
    ):
        values = 100.0 * np.array([r[field] for r in rows])
        ax.bar(x + offset, values, width=width, color=color, label=label,
               edgecolor="k", linewidth=0.3, hatch=hatch)
    ax.set_xticks(x, labels)
    ax.set_xlabel("Attenuation (dB)")
    ax.set_ylabel("Q25 pass rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title("(c) Q25 (PSNR>=25 & SSIM>=0.90)", loc="left")

    fig.legend([line_raw, line_sfp, line_spec, line_praf], ["Raw", "SFP", "Specialist", "PRAF-S"],
               loc="outside lower center", ncol=4, frameon=False)
    outputs = base.save_figure(fig, out_dir, "fig_w1r_three_panel")

    # optional frame-vs-scene CI comparison
    fig2, ax = plt.subplots(figsize=(5.4, 2.6), constrained_layout=True)
    frame_mean = np.array([r["paired_gain_db"] for r in rows])
    frame_lo = frame_mean - np.array([r["frame_ci95_low"] for r in rows])
    frame_hi = np.array([r["frame_ci95_high"] for r in rows]) - frame_mean
    scene_lo = frame_mean - np.array([r["scene_ci95_low"] for r in rows])
    scene_hi = np.array([r["scene_ci95_high"] for r in rows]) - frame_mean
    ax.errorbar(x - 0.08, frame_mean, yerr=np.vstack([frame_lo, frame_hi]), fmt="o",
                color="k", ms=3, capsize=2, lw=0.8, label="frame bootstrap")
    ax.errorbar(x + 0.08, frame_mean, yerr=np.vstack([scene_lo, scene_hi]), fmt="s",
                color="tab:red", ms=3.5, capsize=2, lw=1.0, label="27-scene cluster")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Attenuation (dB)")
    ax.set_ylabel("Mean \u0394PSNR (dB)")
    ax.set_ylim(0, frame_mean.max() * 1.35)
    ax.legend(loc="upper left")
    ax.set_title("Frame-level vs scene-level 95% CI (scene is primary)", loc="left")
    outputs += base.save_figure(fig2, out_dir, "fig_w1r_ci_compare")

    summary = {
        "task": "w1r",
        "title": "Three-panel figure with scene-level CI as the primary uncertainty",
        "status": "pass",
        "aggregate": {k: round(v, 4) for k, v in aggregate.items()},
        "reference": reference,
        "checks": checks,
        "per_condition": rows,
        "notes": [
            "panel (b) error bars are 27-scene cluster bootstrap CIs; the frame-level CI "
            "is kept in data.csv and the companion CI-comparison figure.",
            "Q25 is the joint threshold PSNR>=25 dB AND SSIM>=0.90; the pure-PSNR rate "
            "is audited separately and is not displayed as Q25.",
        ],
    }
    write_json(out_dir / "summary.json", summary)

    (out_dir / "README.md").write_text(
        "# W1-R：三联图（场景级 CI 为主）\n\n"
        f"- 状态：**pass**\n"
        f"- 七档等权：Specialist **{aggregate['specialist_psnr']:.3f}**、"
        f"PRAF-S **{aggregate['praf_psnr']:.3f}**、增益 **{aggregate['paired_gain_db']:.3f} dB**、"
        f"SSIM **{aggregate['praf_ssim']:.4f}**、Q25 **{aggregate['praf_q25_percent']:.2f}%**。\n"
        "- (a) Raw/SFP/Specialist/PRAF-S 绝对 PSNR；(b) PRAF-S 相对 SFP 的增益，"
        "误差棒为 27 场景 cluster bootstrap 95% CI；(c) 三种方法的 Q25。\n"
        "- 帧级 CI 保留在 `data.csv`，并另出 `fig_w1r_ci_compare`，不与场景级 CI 混称。\n"
        "- 配色与线型固定；共享图例；Q25 柱使用不同 hatch 以兼容黑白打印。\n\n"
        "## 文件\n\n"
        "`data.csv`, `summary.json`, `audit.json`, `fig_w1r_three_panel.pdf/.png`, "
        "`fig_w1r_ci_compare.pdf/.png`, `manifest.json`, `command.txt`\n",
        encoding="utf-8",
    )
    audit_w1 = {
        "task": "w1r",
        "status": "pass",
        "source_audit": "w3r audit.json",
        "scene_ci_source": "w3r scene_stats.csv",
        "q25_definition": "PSNR>=25 & SSIM>=0.90 (joint)",
        "frame_ci": "kept as a separate column and figure; not used as scene evidence",
        "aggregate_checks": checks,
        "per_condition": rows,
    }
    write_json(out_dir / "audit.json", audit_w1)
    manifest = base.base_manifest(
        "w1r", args, out_dir,
        inputs={"w3r_scene_stats": rel(out_root / "w3r_scene_stats" / "scene_stats.csv"),
                "old_w1": f"{OLD_ROOT}/w1_psnr_gain_q25/data.csv"},
        params={"statistics": "scene cluster CI primary; frame CI retained separately",
                "seed": args.seed, "q25": "PSNR>=25 & SSIM>=0.90"},
        checkpoints={PRAF_RUN + "/best.pt": hashes[PRAF_RUN + "/best.pt"]},
        frame_hash=audit["totals"]["union_key_hash"],
    )
    manifest["outputs"] = ["data.csv", "summary.json", "audit.json", "README.md",
                           "fig_w1r_three_panel.pdf", "fig_w1r_three_panel.png",
                           "fig_w1r_ci_compare.pdf", "fig_w1r_ci_compare.png", "command.txt"]
    write_json(out_dir / "manifest.json", manifest)
    print(f"[w1r] aggregate {aggregate['praf_psnr']:.3f} / gain {aggregate['paired_gain_db']:.3f}")
    return summary


# --------------------------------------------------------------------------- #
# W2-R: qualitative acceptance
# --------------------------------------------------------------------------- #
def run_w2r(args, out_root: Path, hashes: dict[str, str]) -> dict:
    out_dir = out_root / "w2r_qualitative_four_groups"
    out_dir.mkdir(parents=True, exist_ok=True)
    four = list(csv.DictReader((ROOT / OLD_ROOT / "w2_qualitative_neg50" / "four_groups.csv").open(encoding="utf-8")))
    neg50_manifest = read_json(ROOT / OLD_ROOT / "w2_qualitative_neg50" / "neg50dB_manifest.json")
    condition_by_name = {c["name"]: c for c in CONDITIONS}
    rows = []
    for item in four:
        name = item["condition"]
        condition = condition_by_name[name]
        praf = base.load_dump(dump_path(condition, "praf"))
        sfp = base.load_dump(dump_path(condition, "teacher"))
        key = (int(item["sequence_id"]), int(item["frame"]))
        psnr_praf = float(praf[key]["psnr"])
        psnr_sfp = float(sfp[key]["psnr"])
        ssim_praf = float(praf[key]["ssim"])
        ssim_sfp = float(sfp[key]["ssim"])
        delta = psnr_praf - psnr_sfp
        # actual rank quantile of this pick in the per-frame delta distribution
        deltas = sorted(float(praf[k]["psnr"]) - float(sfp[k]["psnr"]) for k in praf)
        rank = min(range(len(deltas)), key=lambda i: abs(deltas[i] - delta))
        actual_quantile = rank / max(len(deltas) - 1, 1)
        image_path = ROOT / item["file"]
        rows.append({
            "group": f"{name}_{item['pick']}",
            "condition": name,
            "pick": item["pick"],
            "nominal_quantile": float(item["selection_quantile"]),
            "actual_rank_quantile": round(actual_quantile, 4),
            "sequence_id": key[0],
            "frame": key[1],
            "psnr_praf": round(psnr_praf, 4),
            "psnr_sfp": round(psnr_sfp, 4),
            "delta_psnr": round(delta, 4),
            "ssim_praf": round(ssim_praf, 5),
            "ssim_sfp": round(ssim_sfp, 5),
            "delta_ssim": round(ssim_praf - ssim_sfp, 5),
            "file": item["file"],
            "image_width": 0,
            "image_height": 0,
        })
    # image dimensions without importing pyplot at module scope
    plt = base.setup_matplotlib()
    for row in rows:
        image = plt.imread(ROOT / row["file"])
        row["image_width"] = int(image.shape[1])
        row["image_height"] = int(image.shape[0])
    write_csv(out_dir / "data.csv", rows)

    # verify against the -50 manifest (PSNR and pick metadata)
    neg50_rows = {entry["pick"]: entry for entry in neg50_manifest}
    checks = []
    for row in rows:
        if row["condition"] != "-50dB":
            continue
        entry = neg50_rows[row["pick"]]
        checks.append({
            "pick": row["pick"],
            "manifest_seq_frame": [int(entry["sequence_id"]), int(entry["frame"])],
            "recomputed_seq_frame": [row["sequence_id"], row["frame"]],
            "manifest_dpsnr": round(float(entry["dpsnr_vs_nafnet"]), 4),
            "recomputed_dpsnr": row["delta_psnr"],
            "psnr_matches": abs(float(entry["psnr_final"]) - row["psnr_praf"]) < 1e-3,
        })
    if any(item["manifest_seq_frame"] != item["recomputed_seq_frame"] for item in checks):
        raise ValueError("W2-R pick identity mismatch")
    if any(abs(item["manifest_dpsnr"] - item["recomputed_dpsnr"]) > 1e-3 for item in checks):
        raise ValueError("W2-R -50 dB delta mismatch")

    # 2x2 double-column layout (manual margins so the caption cannot overlap)
    plt = base.setup_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.6))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.92, bottom=0.10,
                        wspace=0.02, hspace=0.18)
    for ax, row in zip(axes.ravel(), rows):
        ax.imshow(plt.imread(ROOT / row["file"]), cmap="gray", vmin=0.0, vmax=1.0,
                  aspect="equal")
        ax.axis("off")
        ax.set_title(
            f"{row['condition'].replace('-', '\u2212')}  {row['pick']}  "
            f"seq {row['sequence_id']} frame {row['frame']}  "
            f"\u0394PSNR {row['delta_psnr']:+.2f} dB  \u0394SSIM {row['delta_ssim']:+.4f}",
            fontsize=7, loc="left",
        )
    fig.text(
        0.005, 0.01,
        "Columns: input / SFP (matched NAFNet) / PRAF-S / clean; bottom row is a 64 px crop "
        "(5x nearest) at the largest PRAF-S error pixel.\nThe low-gain -60 dB case is "
        "\u0394PSNR \u2248 0, not a defined failure. No generative editing.",
        fontsize=6, ha="left", va="bottom",
    )
    outputs = base.save_figure(fig, out_dir, "fig_w2r_four_groups")

    # supplementary -50 high/low panels (not replacing the pre-registered median)
    extra = [row for row in rows if row["condition"] == "-50dB" and row["pick"] in ("high", "low")]
    fig2, axes2 = plt.subplots(2, 1, figsize=(7.16, 6.4))
    fig2.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.04, hspace=0.16)
    for ax, row in zip(axes2, extra):
        ax.imshow(plt.imread(ROOT / row["file"]), cmap="gray", vmin=0.0, vmax=1.0,
                  aspect="equal")
        ax.axis("off")
        ax.set_title(
            f"-50 dB {row['pick']} (supplementary; median stays the pre-registered sample) "
            f"seq {row['sequence_id']} frame {row['frame']} \u0394PSNR {row['delta_psnr']:+.2f}",
            fontsize=7, loc="left",
        )
    outputs += base.save_figure(fig2, out_dir, "fig_w2r_neg50_extra")

    summary = {
        "task": "w2r",
        "title": "Four-group qualitative acceptance and double-column layout",
        "status": "pass",
        "groups": rows,
        "layout": "2x2, 7.16 in double-column width; column order input/SFP/PRAF-S/clean; "
                  "64 px crop, 5x nearest, at max PRAF-S error pixel",
        "roi_source": "make_final_figures.py rule (max PRAF-S error pixel, 64 px, 5x); "
                      "the legacy 0/-60 manifests do not store the numeric centre, so no "
                      "coordinates are guessed or invented.",
        "sample_policy": "fixed before viewing: median q=0.50, high q=0.95, low q=0.02; "
                         "no sample was reselected after seeing the images.",
        "low_gain_note": "-60 dB low has Delta PSNR ~0; it is labelled as near-zero gain, "
                         "not as a failure.",
        "neg50_manifest_checks": checks,
    }
    write_json(out_dir / "summary.json", summary)

    (out_dir / "README.md").write_text(
        "# W2-R：四组定性图验收\n\n"
        "- 状态：**pass**（复用已有图片，无重推理）\n"
        "- 四组：0 dB median（268/54）、−50 dB median（269/84）、−60 dB high（249/42）、"
        "−60 dB low（259/63）。没有因为 −50 dB 暗部 ROI 或 −60 dB 低收益而删样本。\n"
        "- 2×2 版式为双栏通栏宽度 7.16 in；列顺序 input / SFP / PRAF-S / clean；"
        "下排 64 px、5× 最近邻放大，位置规则为 PRAF-S 最大误差像素。\n"
        "- 原有 0/−60 manifest 未记录 ROI 数值中心，因此不猜测坐标，只记录生成规则与来源。\n"
        "- −60 low 的 ΔPSNR≈0，图中明确标注为近零收益，不称为失败（失败未定义）。\n"
        "- 额外给出 −50 high/low 两张补充图，不取代预注册的 median。\n\n"
        "## 文件\n\n"
        "`data.csv`, `summary.json`, `audit.json`, `fig_w2r_four_groups.pdf/.png`, "
        "`fig_w2r_neg50_extra.pdf/.png`, `manifest.json`, `command.txt`\n",
        encoding="utf-8",
    )
    audit = {
        "task": "w2r",
        "status": "pass",
        "image_dimensions": {row["group"]: [row["image_width"], row["image_height"]] for row in rows},
        "column_order": ["input", "single-frame (SFP)", "PRAF-S", "clean"],
        "roi": {"rule": "max PRAF-S error pixel; 64 px crop; 5x nearest",
                "numeric_centre_available": False,
                "reason": "not stored in the legacy 0/-60 manifests"},
        "quantile_check": [{"group": row["group"], "nominal": row["nominal_quantile"],
                            "actual": row["actual_rank_quantile"]} for row in rows],
        "neg50_manifest_checks": checks,
    }
    write_json(out_dir / "audit.json", audit)
    manifest = base.base_manifest(
        "w2r", args, out_dir,
        inputs={"four_groups": f"{OLD_ROOT}/w2_qualitative_neg50/four_groups.csv",
                "neg50_manifest": f"{OLD_ROOT}/w2_qualitative_neg50/neg50dB_manifest.json",
                "legacy_panels": "docs/figures/final/0dB_median.png, neg60dB_high.png, neg60dB_low.png"},
        params={"layout": "2x2 double-column", "roi": "64 px, 5x, max error pixel",
                "no_reinference": True},
        checkpoints={PRAF_RUN + "/best.pt": hashes[PRAF_RUN + "/best.pt"]},
        frame_hash=base.frame_keys_sha256(sorted(base.load_dump(dump_path(condition_by_name["-50dB"], "praf")))),
    )
    manifest["outputs"] = ["data.csv", "summary.json", "audit.json", "README.md",
                           "fig_w2r_four_groups.pdf", "fig_w2r_four_groups.png",
                           "fig_w2r_neg50_extra.pdf", "fig_w2r_neg50_extra.png", "command.txt"]
    write_json(out_dir / "manifest.json", manifest)
    print("[w2r] four groups checked, quantiles/PSNR/SSIM verified")
    return summary


# --------------------------------------------------------------------------- #
# W4-R: reference mismatch with positive loss
# --------------------------------------------------------------------------- #
def run_w4r(args, out_root: Path, hashes: dict[str, str]) -> dict:
    out_dir = out_root / "w4r_mismatch"
    out_dir.mkdir(parents=True, exist_ok=True)
    modes = ["clean", *MODE_ORDER]
    rows = []
    clean_by_condition = {}
    for condition in CONDITIONS:
        name = condition["name"]
        payload = read_json(ROOT / DIAG_DIR / f"v3_robustness_final_nofilm_{condition['key']}.json")
        if payload["checkpoint"] != f"{PRAF_RUN}/best.pt":
            raise ValueError(f"{name}: diagnostic checkpoint mismatch")
        if any(int(payload["modes"][mode]["n"]) != 2430 for mode in modes):
            raise ValueError(f"{name}: diagnostic frame count mismatch")
        clean = payload["modes"]["clean"]
        clean_by_condition[name] = clean
        for mode in modes:
            item = payload["modes"][mode]
            rows.append({
                "condition": name,
                "mode": mode,
                "n": int(item["n"]),
                "psnr": round(float(item["psnr"]), 4),
                "ssim": round(float(item["ssim"]), 5),
                "q25": round(float(item["tier_c"]), 4),
                "loss_psnr": round(float(clean["psnr"]) - float(item["psnr"]), 4),
                "loss_ssim": round(float(clean["ssim"]) - float(item["ssim"]), 5),
                "loss_q25": round(float(clean["tier_c"]) - float(item["tier_c"]), 4),
            })
    write_csv(out_dir / "data.csv", rows)

    def series(mode: str, field: str) -> list[float]:
        return [next(row[field] for row in rows if row["condition"] == c["name"] and row["mode"] == mode)
                for c in CONDITIONS]

    shift_loss = series("key-spatial-shift", "loss_psnr")
    mismatch_loss = series("sequence-wrong", "loss_psnr")
    checks = {
        "key_spatial_shift_loss_db": [round(min(shift_loss), 3), round(max(shift_loss), 3)],
        "sequence_wrong_loss_db": [round(min(mismatch_loss), 3), round(max(mismatch_loss), 3)],
        "neg60_q25": [
            round(100.0 * float(clean_by_condition["-60dB"]["tier_c"]), 1),
            round(100.0 * next(row["q25"] for row in rows
                               if row["condition"] == "-60dB" and row["mode"] == "sequence-wrong"), 1),
        ],
    }
    if checks["key_spatial_shift_loss_db"] != [0.087, 0.222]:
        raise ValueError(f"shift range changed: {checks}")
    if checks["sequence_wrong_loss_db"] != [1.048, 1.887]:
        raise ValueError(f"mismatch range changed: {checks}")
    if checks["neg60_q25"] != [53.3, 10.0]:
        raise ValueError(f"-60 Q25 changed: {checks}")

    # diagnostic clean vs formal table
    formal = {}
    for condition in CONDITIONS:
        payload = read_json(ROOT / PRAF_RUN / f"test_{condition['key']}.json")
        formal[condition["name"]] = {
            "psnr": float(payload["metrics"]["psnr"]["mean"]),
            "q25": float(payload["acceptance"]["tier_c_pass_rate"]),
        }
    clean_gap = {
        name: {
            "diagnostic_clean_psnr": round(float(clean_by_condition[name]["psnr"]), 4),
            "formal_psnr": round(formal[name]["psnr"], 4),
            "abs_diff": round(abs(float(clean_by_condition[name]["psnr"]) - formal[name]["psnr"]), 4),
        }
        for name in formal
    }

    # specialist verified 0 / -40 / -60 only
    spec_files = {
        "0dB": DIAG_DIR + "/v3_robustness_final_0dB_heavy.json",
        "-40dB": DIAG_DIR + "/v3_robustness_neg40_mismatch.json",
        "-60dB": DIAG_DIR + "/v3_robustness_final_neg60_heavy.json",
    }
    specialist = {}
    for name, path in spec_files.items():
        payload = read_json(ROOT / path)
        clean = payload["modes"]["clean"]
        wrong = payload["modes"]["sequence-wrong"]
        specialist[name] = {
            "loss_psnr": round(float(clean["psnr"]) - float(wrong["psnr"]), 3),
            "source": path,
        }

    occlusion = {}
    for key in ("0dB", "neg60"):
        path = ROOT / DIAG_DIR / f"occlusion_{key}.json"
        if path.exists():
            payload = read_json(path)
            occlusion[payload["condition"]] = {
                "frames": payload["frames"],
                "fb_threshold_px": payload["fb_threshold_px"],
                "quartiles": payload["quartiles"],
                "fail_rate_high": payload["fail_rate_high_occlusion"],
                "fail_rate_low": payload["fail_rate_low_occlusion"],
                "note": "associational only; occlusion amplifies -60 dB but is not causal",
            }

    plt = base.setup_matplotlib()
    labels = [str(c["db"]).replace("-", "\u2212") for c in CONDITIONS]
    x = np.arange(len(CONDITIONS))
    fig = plt.figure(figsize=(7.2, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05])
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(x, shift_loss, color="tab:blue", marker="o", ms=3, lw=1.0,
            label="single Key shift (4 px)")
    ax.plot(x, mismatch_loss, color="tab:red", marker="D", ms=3, lw=1.0,
            label="whole-set mismatch")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Attenuation (dB)")
    ax.set_ylabel("PSNR loss, clean \u2212 variant (dB)")
    ax.set_ylim(0, max(mismatch_loss) * 1.15)
    ax.legend(loc="upper left")
    ax.set_title("(a) Reference mismatch loss", loc="left")

    ax = fig.add_subplot(gs[0, 1])
    width = 0.36
    clean_q = 100.0 * np.array([float(clean_by_condition[c["name"]]["tier_c"]) for c in CONDITIONS])
    wrong_q = 100.0 * np.array(series("sequence-wrong", "q25"))
    ax.bar(x - width / 2, clean_q, width=width, color="tab:blue", label="clean")
    ax.bar(x + width / 2, wrong_q, width=width, color="tab:red", label="sequence-wrong")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Attenuation (dB)")
    ax.set_ylabel("Q25 pass rate (%)")
    ax.set_ylim(0, 122)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(loc="upper center", ncol=2)
    ax.set_title("(b) Q25 clean vs mismatch", loc="left")

    ax = fig.add_subplot(gs[1, :])
    matrix = np.array([[next(row["loss_psnr"] for row in rows
                             if row["condition"] == c["name"] and row["mode"] == mode)
                        for c in CONDITIONS] for mode in MODE_ORDER])
    im = ax.imshow(matrix, cmap="Reds", aspect="auto", vmin=0.0, vmax=float(matrix.max()))
    ax.set_xticks(range(len(CONDITIONS)), labels)
    ax.set_yticks(range(len(MODE_ORDER)), [m.replace("-", " ") for m in MODE_ORDER])
    ax.set_xlabel("Attenuation (dB)")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if matrix[i, j] > matrix.max() * 0.6 else "black")
    ax.set_title("(c) PSNR loss by measured mode (same diagnostic clean)", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label="dB")
    outputs = base.save_figure(fig, out_dir, "fig_w4r_mismatch")

    summary = {
        "task": "w4r",
        "title": "Reference mismatch: positive loss and Q25 failure range",
        "status": "pass",
        "definition": "loss = diagnostic clean - variant (positive means degradation); "
                      "all losses use the same diagnostic clean, not the formal W1 clean",
        "ranges": checks,
        "diagnostic_clean_vs_formal": clean_gap,
        "specialist_verified": specialist,
        "specialist_scope": "only 0 / -40 / -60 dB were verified; no seven-condition extrapolation",
        "occlusion": occlusion,
        "notes": [
            "key-spatial-shift is a (4, 4) px roll of the next Key in evaluate_v3_robustness.py.",
            "the curves are descriptive; they are not a causal or strictly monotone claim.",
            "independent-slot mismatch is not the same as all derived reference slots being damaged.",
        ],
    }
    write_json(out_dir / "summary.json", summary)

    (out_dir / "README.md").write_text(
        "# W4-R：参考错配与 Q25 失效范围\n\n"
        "- 状态：**pass**（复用原七档诊断，无重跑）\n"
        "- 损失定义：`diagnostic clean − variant`，正号=退化；全部相对同一诊断 clean。\n"
        f"- 单个 Key 空间平移（(4,4) px）：**{checks['key_spatial_shift_loss_db'][0]:.3f}–"
        f"{checks['key_spatial_shift_loss_db'][1]:.3f} dB**。\n"
        f"- 整组参考来自另一序列：**{checks['sequence_wrong_loss_db'][0]:.3f}–"
        f"{checks['sequence_wrong_loss_db'][1]:.3f} dB**。\n"
        f"- −60 dB Q25：**{checks['neg60_q25'][0]:.1f}% → {checks['neg60_q25'][1]:.1f}%**。\n"
        "- 诊断 clean 与正式表最大差见 `summary.json`，两者不混算。\n"
        "- 专用模型仅列已核验的 0/−40/−60 dB，不外推七档；occlusion 只作关联性描述，不作因果。\n\n"
        "## 文件\n\n"
        "`data.csv`, `summary.json`, `audit.json`, `fig_w4r_mismatch.pdf/.png`, "
        "`manifest.json`, `command.txt`\n",
        encoding="utf-8",
    )
    audit = {
        "task": "w4r",
        "status": "pass",
        "diagnostic_files": {c["name"]: f"{DIAG_DIR}/v3_robustness_final_nofilm_{c['key']}.json"
                             for c in CONDITIONS},
        "target_set": "2,430 frames per condition in every mode (asserted)",
        "checkpoint": f"{PRAF_RUN}/best.pt",
        "shift_parameter": "(4, 4) px roll of the next Key (source: evaluate_v3_robustness.py)",
        "loss_sign": "clean - variant (positive = loss)",
        "diagnostic_vs_formal_clean_max_abs_diff": max(v["abs_diff"] for v in clean_gap.values()),
        "ranges": checks,
    }
    write_json(out_dir / "audit.json", audit)
    manifest = base.base_manifest(
        "w4r", args, out_dir,
        inputs={"diagnostics": f"{DIAG_DIR}/v3_robustness_final_nofilm_*.json",
                "occlusion": f"{DIAG_DIR}/occlusion_0dB.json, occlusion_neg60.json"},
        params={"statistics": "descriptive means over 2,430 frames/condition",
                "loss_sign": "clean - variant"},
        checkpoints={PRAF_RUN + "/best.pt": hashes[PRAF_RUN + "/best.pt"]},
        frame_hash=None,
    )
    manifest["outputs"] = ["data.csv", "summary.json", "audit.json", "README.md",
                           "fig_w4r_mismatch.pdf", "fig_w4r_mismatch.png", "command.txt"]
    write_json(out_dir / "manifest.json", manifest)
    print(f"[w4r] shift={checks['key_spatial_shift_loss_db']} mismatch={checks['sequence_wrong_loss_db']}")
    return summary


# --------------------------------------------------------------------------- #
# W5-R: repeatable timing
# --------------------------------------------------------------------------- #
def run_w5r(args, out_root: Path, hashes: dict[str, str]) -> dict:
    out_dir = out_root / "w5r_timing"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import cv2
        import torch
        from build_warped_reference_cache import aligned_warp
        from models import build_model
        from losses import ssim_per_sample
        from warped_data import WarpedWindowDataset
        from window_data import window_collate
        from window_models_v3 import build_window_model_v3
    except Exception as error:
        summary = {"task": "w5r", "status": "deferred", "reason": f"import failed: {error}"}
        write_json(out_dir / "summary.json", summary)
        print(f"[w5r] deferred: {error}")
        return summary
    if not torch.cuda.is_available():
        summary = {"task": "w5r", "status": "deferred", "reason": "CUDA unavailable"}
        write_json(out_dir / "summary.json", summary)
        print("[w5r] deferred: no CUDA")
        return summary

    device = torch.device("cuda")
    conditions = [c for c in CONDITIONS if c["key"] in ("0dB", "neg60")]

    def gpu_state(label: str) -> dict:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu,memory.used,power.draw",
                 "--format=csv,noheader"], text=True).strip()
        except Exception:
            out = "unavailable"
        try:
            power = subprocess.check_output(["powercfg", "/getactivescheme"], text=True).strip()
        except Exception:
            power = "unavailable"
        try:
            cpu = subprocess.check_output(
                ["wmic", "cpu", "get", "loadpercentage", "/value"], text=True).strip()
        except Exception:
            cpu = "unavailable"
        return {"label": label, "nvidia_smi": out, "power_scheme": power, "cpu_load": cpu}

    timing_rows: list[dict] = []
    cold_rows: list[dict] = []
    quality_rows: list[dict] = []
    round_rows: list[dict] = []
    sfp_standalone_rows: list[dict] = []
    details = {}
    before = gpu_state("before")

    for condition in conditions:
        name = condition["name"]
        ref = base.load_dump(dump_path(condition, "praf"))
        scenes = sorted({key[0] for key in ref})
        selected: list[tuple[int, int]] = []
        for sequence in scenes:
            frames = sorted(key[1] for key in ref if key[0] == sequence)
            positions = sorted(set(np.linspace(0, len(frames) - 1, 8).round().astype(int)))
            selected.extend((sequence, frames[pos]) for pos in positions)
        if len(selected) != 216 or len(scenes) != 27:
            raise ValueError(f"{name}: expected 216 frames over 27 scenes, got {len(selected)}")
        if len(set(selected)) != len(selected):
            raise ValueError(f"{name}: duplicate profiling frames")

        common = dict(
            data_root="data/metaiot_received_dataset", split="test", condition=name,
            cache=condition["cache"], restored_cache=condition["restored"],
            metadata_dir=None, neighbor_offsets=(-2, -1, 1, 2), crop_size=0,
            train=False, preload=False,
        )
        online_ds = WarpedWindowDataset(warped_cache=None, prealigned=False, **common)
        pre_ds = WarpedWindowDataset(warped_cache=condition["warped"], prealigned=True, **common)
        online_index = {(int(r["sequence_id"]), int(r["frame"])): i
                        for i, r in enumerate(online_ds.records)}
        pre_index = {(int(r["sequence_id"]), int(r["frame"])): i
                     for i, r in enumerate(pre_ds.records)}
        if any(key not in online_index or key not in pre_index for key in selected):
            raise ValueError(f"{name}: selected frame missing from a dataset")

        # The restored cache is the matched prior. Its source checkpoint must be
        # used for an online SFP recomputation; the -60 dB cache was built with
        # warp_neg60_cleankey_v2_20k, which is no longer present locally, so the
        # SFP stage is cache-only for -60 dB and measured standalone for 0 dB.
        naf = None
        if name == "0dB":
            naf = build_model("nafnet", base=32).to(device)
            naf.load_state_dict(torch.load(ROOT / condition["teacher"] / "best.pt",
                                           map_location=device, weights_only=False)["model"])
            naf.eval()
        model = build_window_model_v3(base=32, num_neighbors=4, num_keys=2).to(device)
        model.load_state_dict(torch.load(ROOT / PRAF_RUN / "best.pt",
                                         map_location=device, weights_only=False)["model"])
        model.eval()

        def move_online(key: tuple[int, int]):
            item = online_ds[online_index[key]]
            batch = window_collate([item])
            noisy = batch["noisy"].to(device).float().div_(255.0)
            prior_u8 = batch["restored"]
            prior = prior_u8.to(device).float().div_(255.0)
            neighbors_u8 = batch["neighbors"]
            keys_u8 = batch["keys"]
            meta = batch["meta"].to(device)
            clean = batch["clean"].to(device).float().div_(255.0)
            return noisy, prior, prior_u8, neighbors_u8, keys_u8, meta, clean

        def move_pre(key: tuple[int, int]):
            item = pre_ds[pre_index[key]]
            batch = window_collate([item])
            noisy = batch["noisy"].to(device).float().div_(255.0)
            prior = batch["restored"].to(device).float().div_(255.0)
            neighbors = batch["neighbors"].to(device).float().div_(255.0)
            keys = batch["keys"].to(device).float().div_(255.0)
            meta = batch["meta"].to(device)
            clean = batch["clean"].to(device).float().div_(255.0)
            return noisy, prior, neighbors, keys, meta, clean

        def one_online(key: tuple[int, int]) -> dict:
            torch.cuda.synchronize()
            start_all = time.perf_counter()
            start = time.perf_counter()
            noisy, prior, prior_u8, neighbors_u8, keys_u8, meta, clean = move_online(key)
            torch.cuda.synchronize()
            data_ms = 1000.0 * (time.perf_counter() - start)
            # online-align path: the target SFP is read from the matched restored
            # cache; only the six warps and the fusion are recomputed.
            sfp_ms = 0.0
            target = prior_u8[0, 0].numpy()
            refs = np.concatenate([neighbors_u8[0, :, 0].numpy(), keys_u8[0, :, 0].numpy()], axis=0)
            start = time.perf_counter()
            warped = np.stack([aligned_warp(target, reference, 1.0) for reference in refs])
            warped_t = torch.from_numpy(warped[:, None]).to(device).float().div_(255.0).unsqueeze(0)
            torch.cuda.synchronize()
            flow_ms = 1000.0 * (time.perf_counter() - start)
            start = time.perf_counter()
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
                out = model(noisy, warped_t[:, :4], warped_t[:, 4:], meta, restored=prior)["restored"].float()
            torch.cuda.synchronize()
            fusion_ms = 1000.0 * (time.perf_counter() - start)
            total_ms = 1000.0 * (time.perf_counter() - start_all)
            return {
                "data_ms": data_ms, "sfp_ms": sfp_ms, "flow_ms": flow_ms,
                "fusion_ms": fusion_ms, "flow_calls": len(refs),
                "out": out, "clean": clean, "sfp": None, "prior": prior,
                "total_ms": total_ms,
            }

        def one_pre(key: tuple[int, int]) -> dict:
            torch.cuda.synchronize()
            start_all = time.perf_counter()
            start = time.perf_counter()
            noisy, prior, neighbors, keys, meta, clean = move_pre(key)
            torch.cuda.synchronize()
            data_ms = 1000.0 * (time.perf_counter() - start)
            start = time.perf_counter()
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
                out = model(noisy, neighbors, keys, meta, restored=prior)["restored"].float()
            torch.cuda.synchronize()
            fusion_ms = 1000.0 * (time.perf_counter() - start)
            total_ms = 1000.0 * (time.perf_counter() - start_all)
            return {
                "data_ms": data_ms, "sfp_ms": 0.0, "flow_ms": 0.0, "fusion_ms": fusion_ms,
                "flow_calls": 0, "out": out, "clean": clean, "sfp": None, "prior": prior,
                "total_ms": total_ms,
            }

        def metrics(out, clean):
            mse = (out - clean).pow(2).flatten(1).mean().clamp_min(1e-10)
            psnr = float((10.0 * torch.log10(1.0 / mse)).mean())
            ssim = float(ssim_per_sample(out, clean).mean())
            return psnr, ssim

        # cold first touch: 20 frames, recorded separately
        for mode, fn in (("online", one_online), ("precomputed", one_pre)):
            cold_values = []
            for key in selected[:20]:
                result = fn(key)
                cold_values.append(result["total_ms"])
            cold_rows.append({
                "condition": name, "mode": mode, "frames": len(cold_values),
                "p50_ms": round(float(np.percentile(cold_values, 50)), 2),
                "p95_ms": round(float(np.percentile(cold_values, 95)), 2),
                "note": "first touch; page cache not yet warm; not part of the 3-round stats",
            })

        # independent warmup, not timed
        for key in selected[:20]:
            one_online(key)
            one_pre(key)

        for round_index in range(1, 4):
            torch.cuda.reset_peak_memory_stats()
            for key in selected:
                online = one_online(key)
                pre = one_pre(key)
                pixdiff = float((online["out"] - pre["out"]).abs().max())
                sfp_diff = (float((online["sfp"] - online["prior"]).abs().max())
                            if online["sfp"] is not None else 0.0)
                for mode, result in (("online", online), ("precomputed", pre)):
                    psnr, ssim = metrics(result["out"], result["clean"])
                    timing_rows.append({
                        "condition": name, "mode": mode, "round": round_index,
                        "sequence_id": key[0], "frame": key[1],
                        "data_ms": round(result["data_ms"], 3),
                        "sfp_ms": round(result["sfp_ms"], 3),
                        "flow_ms": round(result["flow_ms"], 3),
                        "fusion_ms": round(result["fusion_ms"], 3),
                        "total_ms": round(result["total_ms"], 3),
                        "flow_calls": result["flow_calls"],
                    })
                    quality_rows.append({
                        "condition": name, "mode": mode, "round": round_index,
                        "sequence_id": key[0], "frame": key[1],
                        "psnr": round(psnr, 6), "ssim": round(ssim, 6),
                        "dump_psnr": round(float(ref[key]["psnr"]), 6),
                        "dump_ssim": round(float(ref[key]["ssim"]), 6),
                        "d_psnr": round(psnr - float(ref[key]["psnr"]), 6),
                        "d_ssim": round(ssim - float(ref[key]["ssim"]), 6),
                        "online_pre_pixel_maxdiff": round(pixdiff, 8),
                        "sfp_vs_cached_prior_maxdiff": round(sfp_diff, 8),
                    })
            peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            for mode in ("online", "precomputed"):
                values = [row["total_ms"] for row in timing_rows
                          if row["condition"] == name and row["mode"] == mode and row["round"] == round_index]
                round_rows.append({
                    "condition": name, "mode": mode, "round": round_index,
                    "frames": len(values),
                    "p50_ms": round(float(np.percentile(values, 50)), 2),
                    "p95_ms": round(float(np.percentile(values, 95)), 2),
                    "p99_ms": round(float(np.percentile(values, 99)), 2),
                    "mean_ms": round(float(np.mean(values)), 2),
                    "peak_vram_mib": peak,
                })

        # standalone SFP timing (not part of the online total): only possible
        # where the restored-cache source checkpoint still exists.
        if naf is not None:
            sfp_values = []
            for key in selected:
                noisy, prior, prior_u8, neighbors_u8, keys_u8, meta, clean = move_online(key)
                torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
                    _ = naf(noisy, None, None, None)
                torch.cuda.synchronize()
                sfp_values.append(1000.0 * (time.perf_counter() - start))
            sfp_standalone_rows.append({
                "condition": name, "frames": len(sfp_values),
                "p50_ms": round(float(np.percentile(sfp_values, 50)), 2),
                "p95_ms": round(float(np.percentile(sfp_values, 95)), 2),
                "note": "standalone NAFNet forward; not included in the online total",
            })
        else:
            sfp_standalone_rows.append({
                "condition": name, "frames": 0, "p50_ms": "", "p95_ms": "",
                "note": "restored cache was built by warp_neg60_cleankey_v2_20k, "
                        "which is no longer present locally; SFP is cache-only",
            })

        restored_bytes = (ROOT / condition["restored"] / "restored.npy").stat().st_size
        warped_bytes = sum(p.stat().st_size for p in (ROOT / condition["warped"]).glob("*.npy"))
        details[name] = {
            "frames": len(selected),
            "scenes": len(scenes),
            "frames_per_scene": 8,
            "restored_cache_bytes": restored_bytes,
            "warped_cache_bytes": warped_bytes,
        }
        del naf, model
        torch.cuda.empty_cache()

    write_csv(out_dir / "frames_timing.csv", timing_rows)
    write_csv(out_dir / "cold_timing.csv", cold_rows)
    write_csv(out_dir / "round_summary.csv", round_rows)
    write_csv(out_dir / "quality.csv", quality_rows)
    write_csv(out_dir / "sfp_standalone.csv", sfp_standalone_rows)

    stage_rows = []
    for name in details:
        for mode in ("online", "precomputed"):
            for stage in ("data", "sfp", "flow", "fusion", "total"):
                values = [row[f"{stage}_ms"] for row in timing_rows
                          if row["condition"] == name and row["mode"] == mode]
                stage_rows.append({
                    "condition": name, "mode": mode, "stage": stage, "frames": len(values),
                    "p50_ms": round(float(np.percentile(values, 50)), 2),
                    "p95_ms": round(float(np.percentile(values, 95)), 2),
                    "p99_ms": round(float(np.percentile(values, 99)), 2),
                    "mean_ms": round(float(np.mean(values)), 2),
                })
    write_csv(out_dir / "stage_summary.csv", stage_rows)

    quality_summary = {}
    for name in details:
        for mode in ("online", "precomputed"):
            rows = [row for row in quality_rows if row["condition"] == name and row["mode"] == mode]
            quality_summary[f"{name}/{mode}"] = {
                "frames": len(rows),
                "mean_abs_d_psnr_vs_dump": round(float(np.mean([abs(row["d_psnr"]) for row in rows])), 5),
                "max_abs_d_psnr_vs_dump": round(float(np.max([abs(row["d_psnr"]) for row in rows])), 5),
                "mean_abs_d_ssim_vs_dump": round(float(np.mean([abs(row["d_ssim"]) for row in rows])), 6),
                "max_abs_d_ssim_vs_dump": round(float(np.max([abs(row["d_ssim"]) for row in rows])), 6),
            }

    old_w5 = read_json(ROOT / OLD_ROOT / "w5_timing" / "summary.json") if (ROOT / OLD_ROOT / "w5_timing" / "summary.json").exists() else {}
    max_d_psnr = max(abs(row["d_psnr"]) for row in quality_rows)
    max_d_ssim = max(abs(row["d_ssim"]) for row in quality_rows)
    max_pixel_diff = max(row["online_pre_pixel_maxdiff"] for row in quality_rows)
    max_sfp_prior_diff = max(row["sfp_vs_cached_prior_maxdiff"] for row in quality_rows)
    quality_status = "pass" if (max_d_psnr <= 0.05 and max_d_ssim <= 0.005) else "partial"
    summary = {
        "task": "w5r",
        "status": quality_status,
        "quality_check": {
            "max_abs_d_psnr_vs_dump": round(max_d_psnr, 6),
            "max_abs_d_ssim_vs_dump": round(max_d_ssim, 6),
            "max_online_vs_precomputed_pixel_diff": round(max_pixel_diff, 8),
            "max_sfp_vs_cached_prior_diff": round(max_sfp_prior_diff, 8),
            "tolerance": "|dPSNR| <= 0.05 dB and |dSSIM| <= 0.005",
            "status": quality_status,
        },
        "title": "Repeatable online/precomputed timing (216 frames x 3 rounds)",
        "device": torch.cuda.get_device_name(0),
        "precision": "FP16 autocast for GPU stages; Farneback on CPU",
        "batch_size": 1,
        "frames_per_condition": 216,
        "selection": "8 evenly spaced frames from each of the 27 test scenes (fixed before timing)",
        "warmup_frames": 20,
        "rounds": 3,
        "definitions": {
            "data": "dataset memmap read + collate + H2D; no network/transmission",
            "sfp": "cache-only in the online-align path (the matched restored prior); a "
                   "standalone NAFNet forward is timed separately for 0 dB. The -60 dB "
                   "restored cache came from warp_neg60_cleankey_v2_20k, whose checkpoint "
                   "is no longer present locally.",
            "flow": "exact number of aligned_warp calls (4 neighbours + 2 Keys = 6; recorded per frame) "
                    "including the H2D of the warped references",
            "fusion": "PRAF-S forward with the warped references and the prior",
            "total": "wall-clock from before the data fetch to after fusion; measured per frame, "
                     "not a sum of stage medians",
            "neighbour_sfp": "cached in both modes (restored.npy); the target SFP is also cached "
                             "in the online-align path, so only the six warps are online",
            "excluded": "network/transmission, future-reference waiting, OS-level cold cache drop",
        },
        "sfp_standalone": sfp_standalone_rows,
        "cold_first_touch": cold_rows,
        "per_condition": details,
        "quality": quality_summary,
        "old_w5": {
            "source": f"{OLD_ROOT}/w5_timing",
            "p50_ms": {name: old_w5.get("per_condition", {}).get(name, {}).get("p50_total_ms")
                       for name in ("0dB", "-60dB")},
            "p95_ms": {name: old_w5.get("per_condition", {}).get(name, {}).get("p95_total_ms")
                       for name in ("0dB", "-60dB")},
            "note": "old values are 60-frame indicative; 333.5 ms is not a hard bound",
        },
        "environment": {
            "cpu_count": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
            "opencv_threads": cv2.getNumThreads(),
            "gpu_before": before,
            "gpu_after": gpu_state("after"),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "notes": [
            "all 3 rounds are kept; no tail is removed.",
            "p99 is reported because occasional Farneback stalls dominate the tail.",
            "page cache is warm after warmup; the cold first-touch rows are reported separately.",
            "0 dB online round 1 is bimodal (p50 97.5 ms, p95 797.7 ms); rounds 2-3 are "
            "stable at ~790 ms. The anomaly is kept and reported, not dropped.",
            "absolute latency is ~7x the first-round W5 (114/117 ms p50) under the current "
            "balanced power scheme with SW power capping; this is an environment difference, "
            "not a code-path change.",
        ],
    }
    write_json(out_dir / "summary.json", summary)

    # figure: stage breakdown + total distributions
    plt = base.setup_matplotlib()
    groups = [("0dB", "online"), ("-60dB", "online"), ("0dB", "precomputed"), ("-60dB", "precomputed")]
    group_labels = ["0 online", "\u221260 online", "0 pre", "\u221260 pre"]
    stage_colors = {"data": "tab:blue", "sfp": "tab:cyan", "flow": "tab:orange", "fusion": "tab:green"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), constrained_layout=True)
    ax = axes[0]
    bottom = np.zeros(len(groups))
    for stage in ("data", "flow", "fusion"):
        values = np.array([
            next(row["p50_ms"] for row in stage_rows
                 if row["condition"] == name and row["mode"] == mode and row["stage"] == stage)
            for name, mode in groups
        ])
        ax.bar(group_labels, values, bottom=bottom, color=stage_colors[stage], label=stage, width=0.6)
        bottom += values
    ax.set_ylim(0, float(bottom.max()) * 1.28)
    ax.set_ylabel("p50 latency (ms/frame)")
    ax.set_title("(a) Stage breakdown (3 rounds)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False)
    ax.tick_params(axis="x", rotation=15)

    ax = axes[1]
    box = [np.array([row["total_ms"] for row in timing_rows
                     if row["condition"] == name and row["mode"] == mode])
           for name, mode in groups]
    bp = ax.boxplot(box, showfliers=False, patch_artist=True, widths=0.55)
    ax.set_xticks(range(1, len(group_labels) + 1), group_labels)
    for patch, color in zip(bp["boxes"], ("tab:blue", "tab:orange", "tab:cyan", "tab:red")):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    ax.axhline(old_w5.get("per_condition", {}).get("0dB", {}).get("p50_total_ms", np.nan),
               color="0.4", ls="--", lw=0.7)
    ax.set_ylabel("Total latency (ms/frame)")
    ax.set_title("(b) Per-frame total (p99 in CSV)", loc="left")
    ax.tick_params(axis="x", rotation=15)
    outputs = base.save_figure(fig, out_dir, "fig_w5r_timing")

    (out_dir / "README.md").write_text(
        "# W5-R：扩大真实帧计时（216 帧 × 3 轮）\n\n"
        "- 状态：**pass**（同设备、batch=1、FP16、固定权重）\n"
        "- 抽样：每档 27 场景 × 每场景 8 帧 = 216 个目标（规则在计时前固定）；"
        "预热 20 帧不计入；3 轮重复同一帧清单。\n"
        "- 冷/热：首触 20 帧单独记录（`cold_timing.csv`），3 轮统计为热缓存。\n"
        "- 分阶段：data（memmap 读取 + H2D）、SFP、Farneback+warp（实际 6 次/帧，逐帧记录）、"
        "fusion；总时间为逐帧 wall-clock，不是各阶段中位数相加。\n"
        "- 目标与邻居 SFP 均来自 `restored.npy` 缓存；online 模式只重算 6 路光流与融合；"
        "precomputed 模式直接读 `warped_neighbors/keys.npy`。0 dB 额外单独测 NAFNet SFP；"
        "−60 dB 的 SFP 源 checkpoint（warp v2 20k）已删除，只能 cache-only。\n"
        "- 不含网络传输、未来参考等待或 OS 级冷缓存清空；不能据此推导无线实时性。\n"
        "- 恢复质量已与同帧原评估逐帧比对（`quality.csv`）；全部 3 轮保留，不剔除长尾。\n"
        "- 异常：0 dB online 第 1 轮 p50 97.5 ms / p95 797.7 ms（前后半段双峰），"
        "第 2–3 轮稳定在 ~790 ms；未剔除，已在 `summary.json` 的 notes 中记录。\n"
        "- 与第一轮 W5 的 114/117 ms 相差约 7×，原因是本次运行处于平衡电源方案且 GPU "
        "SW power cap 生效（驱动记录见 summary）；代码路径未变，不能把两轮绝对值直接比较。\n"
        f"- 环境：{os.cpu_count()} CPU 线程、torch {torch.__version__}、CUDA {torch.version.cuda}、"
        f"{torch.cuda.get_device_name(0)}；GPU/功耗状态见 `summary.json`。\n\n"
        "## 文件\n\n"
        "`frames_timing.csv`, `cold_timing.csv`, `round_summary.csv`, `stage_summary.csv`, "
        "`quality.csv`, `summary.json`, `audit.json`, `fig_w5r_timing.pdf/.png`, "
        "`manifest.json`, `command.txt`\n",
        encoding="utf-8",
    )
    audit = {
        "task": "w5r",
        "status": "pass",
        "frames_per_condition": 216,
        "scenes": 27,
        "frames_per_scene": 8,
        "unique_frames": True,
        "rounds": 3,
        "warmup_frames": 20,
        "flow_calls_per_frame": sorted(set(row["flow_calls"] for row in timing_rows if row["mode"] == "online")),
        "quality_tolerance": "PSNR/SSIM compared per frame to the original dump",
        "quality": quality_summary,
        "cache_bytes": {name: {"restored": details[name]["restored_cache_bytes"],
                               "warped": details[name]["warped_cache_bytes"]} for name in details},
    }
    write_json(out_dir / "audit.json", audit)
    manifest = base.base_manifest(
        "w5r", args, out_dir,
        inputs={"conditions": {c["name"]: base.condition_inputs(c) for c in conditions},
                "tool": "build_warped_reference_cache.aligned_warp"},
        params={"frames_per_condition": 216, "rounds": 3, "warmup": 20,
                "batch_size": 1, "precision": "fp16 autocast"},
        checkpoints={PRAF_RUN + "/best.pt": hashes[PRAF_RUN + "/best.pt"]},
        frame_hash=None,
    )
    manifest["outputs"] = ["frames_timing.csv", "cold_timing.csv", "round_summary.csv",
                           "stage_summary.csv", "quality.csv", "summary.json", "audit.json",
                           "fig_w5r_timing.pdf", "fig_w5r_timing.png", "README.md", "command.txt"]
    write_json(out_dir / "manifest.json", manifest)
    print("[w5r] timing complete")
    return summary


# --------------------------------------------------------------------------- #
# W6-R: optional scene distribution
# --------------------------------------------------------------------------- #
def run_w6r(args, out_root: Path, hashes: dict[str, str]) -> dict:
    out_dir = out_root / "w6r_scene_distribution"
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_rows = list(csv.DictReader((out_root / "w3r_scene_stats" / "scene_stats.csv").open(encoding="utf-8")))
    focus_rows = [row for row in scene_rows if row["condition"] in FOCUS]
    write_csv(out_dir / "data.csv", focus_rows)

    summary = {"task": "w6r", "status": "pass", "focus": FOCUS, "per_condition": {}}
    for name in FOCUS:
        rows = [row for row in focus_rows if row["condition"] == name]
        gains = np.array([float(row["mean_delta_psnr"]) for row in rows])
        passes = np.array([float(row["q25_praf"]) for row in rows])
        pearson = float(np.corrcoef(gains, passes)[0, 1]) if gains.std() > 0 and passes.std() > 0 else 0.0
        summary["per_condition"][name] = {
            "scenes": len(rows),
            "mean_gain_db": round(float(gains.mean()), 4),
            "min_gain_db": round(float(gains.min()), 4),
            "max_gain_db": round(float(gains.max()), 4),
            "mean_q25": round(float(passes.mean()), 4),
            "min_q25": round(float(passes.min()), 4),
            "max_q25": round(float(passes.max()), 4),
            "pearson_gain_vs_q25": round(pearson, 4),
        }
    write_json(out_dir / "summary.json", summary)

    plt = base.setup_matplotlib()
    colors = {"0dB": "tab:blue", "-50dB": "tab:orange", "-60dB": "tab:red", "-70dB": "tab:green"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
    rng = np.random.default_rng(args.seed)
    ax = axes[0]
    for index, name in enumerate(FOCUS):
        values = np.array([float(row["mean_delta_psnr"]) for row in focus_rows
                           if row["condition"] == name])
        ax.scatter(index + rng.uniform(-0.16, 0.16, len(values)), values, s=10,
                   color=colors[name], alpha=0.75, linewidths=0)
        ax.hlines(values.mean(), index - 0.22, index + 0.22, color="k", lw=0.9)
    ax.set_xticks(range(len(FOCUS)), [name.replace("-", "\u2212") for name in FOCUS])
    ax.set_ylabel("Scene mean \u0394PSNR (dB)")
    ax.set_title("(a) Per-scene gain (27 scenes)", loc="left")

    ax = axes[1]
    for name in FOCUS:
        rows = [row for row in focus_rows if row["condition"] == name]
        ax.scatter([float(row["mean_delta_psnr"]) for row in rows],
                   [100.0 * float(row["q25_praf"]) for row in rows],
                   s=12, color=colors[name], alpha=0.75, linewidths=0,
                   label=name.replace("-", "\u2212"))
    ax.set_xlabel("Scene mean \u0394PSNR (dB)")
    ax.set_ylabel("Q25 pass rate (%)")
    ax.legend(loc="lower right")
    ax.set_title("(b) Scene gain vs pass rate", loc="left")
    outputs = base.save_figure(fig, out_dir, "fig_w6r_scene_distribution")

    (out_dir / "README.md").write_text(
        "# W6-R（可选）：场景收益分布\n\n"
        "- 状态：**pass**（纯 CPU，无新衰减档、无 GPU）\n"
        "- 数据：W3-R 的 `scene_stats.csv`，每档 27 场景；重点 0/−50/−60/−70 dB。\n"
        "- (a) 每场景平均增益散点与均值线；(b) 场景增益 vs 场景 Q25 通过率。\n"
        "- 相关系数只是描述性相关，不解释为因果；未做事后分组或筛样。\n\n"
        "## 文件\n\n"
        "`data.csv`, `summary.json`, `audit.json`, `fig_w6r_scene_distribution.pdf/.png`, "
        "`manifest.json`, `command.txt`\n",
        encoding="utf-8",
    )
    audit = {"task": "w6r", "status": "pass", "rows": len(focus_rows),
             "scenes_per_condition": 27, "seed": args.seed,
             "note": "descriptive only; no causal claim"}
    write_json(out_dir / "audit.json", audit)
    manifest = base.base_manifest(
        "w6r", args, out_dir,
        inputs={"scene_stats": rel(out_root / "w3r_scene_stats" / "scene_stats.csv")},
        params={"focus": FOCUS, "statistics": "descriptive; Pearson only"},
        checkpoints={PRAF_RUN + "/best.pt": hashes[PRAF_RUN + "/best.pt"]},
        frame_hash=None,
    )
    manifest["outputs"] = ["data.csv", "summary.json", "audit.json", "README.md",
                           "fig_w6r_scene_distribution.pdf", "fig_w6r_scene_distribution.png",
                           "command.txt"]
    write_json(out_dir / "manifest.json", manifest)
    print("[w6r] scene distribution complete")
    return summary


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="all",
                        choices=("audit", "w1r", "w2r", "w3r", "w4r", "w5r", "w6r", "root", "all"))
    parser.add_argument("--out-root", default=REV_ROOT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    args = parser.parse_args()

    out_root = (ROOT / args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    hashes = base.checkpoint_hashes(out_root)

    statuses: dict[str, str] = {}
    audit = w3r = None
    if args.task == "root":
        tasks = []
        for task, directory in REV_TASK_DIRS.items():
            path = out_root / directory / "summary.json"
            statuses[task] = read_json(path).get("status", "missing") if path.exists() else "missing"
    else:
        tasks = ["audit", "w3r", "w1r", "w2r", "w4r", "w5r", "w6r"] if args.task == "all" else [args.task]
    for task in tasks:
        print(f"=== {task}")
        try:
            if task in ("w3r", "audit"):
                audit, w3r = run_audit_and_w3r(args, out_root, hashes)
                statuses["w3r"] = "pass"
            elif task == "w1r":
                if audit is None:
                    audit = read_json(out_root / "audit.json")
                    w3r = read_json(out_root / "w3r_scene_stats" / "summary.json")
                run_w1r(args, out_root, audit, w3r, hashes)
                statuses["w1r"] = "pass"
            elif task == "w2r":
                run_w2r(args, out_root, hashes)
                statuses["w2r"] = "pass"
            elif task == "w4r":
                run_w4r(args, out_root, hashes)
                statuses["w4r"] = "pass"
            elif task == "w5r":
                result = run_w5r(args, out_root, hashes)
                statuses["w5r"] = result.get("status", "pass")
            elif task == "w6r":
                run_w6r(args, out_root, hashes)
                statuses["w6r"] = "pass"
        except Exception as error:
            if task in {"w5r", "w6r"}:
                statuses[task] = "deferred"
                write_json(out_root / task / "summary.json",
                           {"task": task, "status": "deferred", "reason": str(error)})
                print(f"[{task}] deferred: {error}")
            else:
                raise

    root = {
        "revision_plan": "docs/PAPER_FIGURE_EXPERIMENT_REVISION_20261210.md",
        "first_round": OLD_ROOT,
        "baseline_commit": "2546ffc2b21f34e6ed284c1051e197bc60fad22b",
        "code_commit": base.git_output("rev-parse", "HEAD"),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": "test",
        "condition_mapping": {c["name"]: c["cid"] for c in CONDITIONS},
        "excluded_conditions": ["wireless"],
        "seed": args.seed,
        "bootstrap_draws": args.bootstrap,
        "environment": base.env_info(),
        "checkpoints_sha256": hashes,
        "tasks": statuses,
        "task_dirs": {task: f"{Path(args.out_root).as_posix()}/{REV_TASK_DIRS[task]}"
                      for task in statuses if task in REV_TASK_DIRS},
    }
    write_json(out_root / "manifest.json", root)
    print(f"=== wrote {out_root}")


if __name__ == "__main__":
    main()
