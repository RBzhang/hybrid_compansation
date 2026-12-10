#!/usr/bin/env python
r"""Seven-condition (wired 0/-10/-20/-40/-50/-60/-70 dB) paper figures.

Implements the plan in ``docs/PAPER_FIGURE_EXPERIMENT_PLAN.md`` (2026-12-10):

* W1  PSNR / paired-gain / Q25 panel          -- aggregation only
* W2  -50 dB median qualitative panel          -- reuses ``make_final_figures.py``
* W3  scene-level paired CI and gain ECDFs     -- dump analysis
* W4  reference-mismatch and Q25 panel         -- existing diagnostics
* W5  online-align stage latency (optional)    -- small profiling run

No retraining, no condition-id / normalisation change, ``wireless`` excluded.
Every task writes ``data.csv``, ``summary.json``, a vector PDF + PNG and a
``manifest.json`` with the fixed commit, checkpoint hashes, caches, seed, ROI
and statistics type.

    & $py .\paper_figures_wired7.py --task all
    & $py .\paper_figures_wired7.py --task w1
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
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PRAF_RUN = "runs/window_v3_mixed_distill_nofilm_heavy_275k"
DEFAULT_OUT = "runs/paper_figures_wired7_20261210"
PAIRED_DIR = "runs/paired_final_single_vs_nafnet"
DIAG_DIR = "runs/diagnostics"

TASK_DIRS = {
    "w1": "w1_psnr_gain_q25",
    "w2": "w2_qualitative_neg50",
    "w3": "w3_scene_ci",
    "w4": "w4_mismatch",
    "w5": "w5_timing",
}

CONDITIONS = [
    dict(name="0dB", key="0dB", db=0, cid=0,
         cache="data/array_cache_0dB",
         restored="data/array_cache_restored_nafnet_0dB",
         warped="data/array_cache_warped_nafnet_0dB",
         specialist="runs/window_v3_nafnet_0dB_ssim_heavy_v1",
         teacher="runs/nafnet_0dB_v1"),
    dict(name="-10dB", key="neg10", db=-10, cid=1,
         cache="data/array_cache_mid",
         restored="data/array_cache_restored_nafnet_neg10",
         warped="data/array_cache_warped_nafnet_neg10",
         specialist="runs/window_v3_nafnet_neg10_ssim_heavy_v1",
         teacher="runs/nafnet_neg10_v1"),
    dict(name="-20dB", key="neg20", db=-20, cid=2,
         cache="data/array_cache_mid",
         restored="data/array_cache_restored_nafnet_neg20",
         warped="data/array_cache_warped_nafnet_neg20",
         specialist="runs/window_v3_nafnet_neg20_ssim_heavy_v1",
         teacher="runs/nafnet_neg20_v1"),
    dict(name="-40dB", key="neg40", db=-40, cid=3,
         cache="data/array_cache_mild",
         restored="data/array_cache_restored_neg40",
         warped="data/array_cache_warped_neg40",
         specialist="runs/window_v3_neg40_mismatch_v1",
         teacher="runs/nafnet_neg40_v1"),
    dict(name="-50dB", key="neg50", db=-50, cid=4,
         cache="data/array_cache_severe",
         restored="data/array_cache_restored_neg50",
         warped="data/array_cache_warped_neg50",
         specialist="runs/window_v3_neg50_ssim_heavy_v1",
         teacher="runs/nafnet_neg50_v1"),
    dict(name="-60dB", key="neg60", db=-60, cid=5,
         cache="data/array_cache_neg60_transfer",
         restored="data/array_cache_restored_neg60",
         warped="data/array_cache_warped_neg60",
         specialist="runs/window_v3_neg60_ssim_heavy_v1",
         teacher="runs/nafnet_neg60_nonkey_v1"),
    dict(name="-70dB", key="neg70", db=-70, cid=6,
         cache="data/array_cache_severe",
         restored="data/array_cache_restored_neg70",
         warped="data/array_cache_warped_neg70",
         specialist="runs/window_v3_neg70_mismatch_v1",
         teacher="runs/nafnet_neg70_nonkey_v1"),
]

# Presentation order of the diagnostic modes; clean is the reference.
MODE_ORDER = [
    "key-wrong",
    "neighbour-wrong",
    "key-shifted",
    "neighbour-shift",
    "key-spatial-shift",
    "half-wrong",
    "sequence-wrong",
]

PLOT_MODES = ["key-wrong", "half-wrong", "key-spatial-shift", "sequence-wrong"]


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def rel(path: str | Path) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_dump(path: str | Path) -> dict[tuple[int, int], dict]:
    rows: dict[tuple[int, int], dict] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (int(row["sequence_id"]), int(row["frame"]))
            if key in rows:
                raise ValueError(f"duplicate frame {key} in {path}")
            rows[key] = row
    if not rows:
        raise ValueError(f"empty dump {path}")
    return rows


def q25(rows: dict[tuple[int, int], dict]) -> float:
    values = [(float(r["psnr"]) >= 25.0) and (float(r["ssim"]) >= 0.90) for r in rows.values()]
    return float(np.mean(values))


def mean_of(rows: dict[tuple[int, int], dict], field: str) -> float:
    return float(np.mean([float(r[field]) for r in rows.values()]))


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def frame_keys_sha256(keys: list[tuple[int, int]]) -> str:
    digest = hashlib.sha256()
    for sequence, frame in sorted(keys):
        digest.update(f"{sequence},{frame}\n".encode())
    return digest.hexdigest()


def git_output(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def env_info() -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    import matplotlib
    info["matplotlib"] = matplotlib.__version__
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        info["torch"] = "not importable"
    return info


def checkpoint_hashes(out_root: Path) -> dict[str, str]:
    cache_path = out_root / "checkpoint_sha256.json"
    if cache_path.exists():
        return read_json(cache_path)
    targets: list[str] = [f"{PRAF_RUN}/best.pt"]
    for condition in CONDITIONS:
        targets.append(f"{condition['specialist']}/best.pt")
        targets.append(f"{condition['teacher']}/best.pt")
    hashes: dict[str, str] = {}
    for path in targets:
        full = ROOT / path
        hashes[path] = sha256_file(full) if full.exists() else "MISSING"
    write_json(cache_path, hashes)
    return hashes


def bootstrap_mean_ci(values: np.ndarray, draws: int, seed: int) -> tuple[float, float]:
    """Percentile CI of the mean (chunked so 17k-frame joints stay in memory)."""
    rng = np.random.default_rng(seed)
    n = values.size
    means = np.empty(draws, dtype=np.float64)
    chunk = max(1, min(draws, 1_000_000 // max(n, 1)))
    for start in range(0, draws, chunk):
        stop = min(start + chunk, draws)
        index = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = values[index].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bootstrap_cluster_ci(scene_values: np.ndarray, draws: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = scene_values.size
    means = np.empty(draws, dtype=np.float64)
    for index in range(draws):
        pick = rng.integers(0, n, size=n)
        means[index] = scene_values[pick].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})


def save_figure(fig, out_dir: Path, stem: str) -> list[str]:
    import matplotlib.pyplot as plt
    pdf = out_dir / f"{stem}.pdf"
    png = out_dir / f"{stem}.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    plt.close(fig)
    return [rel(pdf), rel(png)]


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 6.5,
        "legend.frameon": False,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })
    return plt


def base_manifest(task: str, args, out_dir: Path, inputs: dict, params: dict,
                  checkpoints: dict[str, str], frame_hash: str | None) -> dict:
    command = " ".join([Path(sys.executable).name, *sys.argv])
    command_path = out_dir / "command.txt"
    if not command_path.exists():
        command_path.write_text(command + "\n", encoding="utf-8")
    return {
        "task": task,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "plan": "docs/PAPER_FIGURE_EXPERIMENT_PLAN.md",
        "code_commit": git_output("rev-parse", "HEAD"),
        "working_tree_dirty": bool(git_output("status", "--porcelain")),
        "split": "test",
        "frames_per_condition": 2430,
        "condition_mapping": {c["name"]: c["cid"] for c in CONDITIONS},
        "excluded_conditions": ["wireless"],
        "seed": args.seed,
        "bootstrap_draws": args.bootstrap,
        "frame_keys_sha256": frame_hash,
        "checkpoints": checkpoints,
        "environment": env_info(),
        "inputs": inputs,
        "params": params,
        "outputs": sorted(p.name for p in out_dir.iterdir() if p.is_file()),
        "command": command,
    }


def condition_inputs(condition: dict) -> dict:
    return {
        "cache": condition["cache"],
        "restored_cache": condition["restored"],
        "warped_cache": condition["warped"],
        "specialist_run": condition["specialist"],
        "teacher_run": condition["teacher"],
        "praf_run": PRAF_RUN,
    }


def cross_check_external(out_root: Path, rows: list[dict], aggregate: dict) -> dict:
    """Compare the local seven-condition aggregates with the paper-repo CSVs.

    The CSVs in ``external/`` were fetched from RBzhang/Hybrid_video at a fixed
    commit (see ``external/SOURCE.json``) and are read only; they are never used
    to build the local numbers.
    """
    ext = out_root / "external"
    shared_path = ext / "window_v3_wired7_shared.csv"
    summary_path = ext / "window_v3_wired7_summary.csv"
    if not shared_path.exists() or not summary_path.exists():
        return {
            "status": "not_available",
            "note": "external/window_v3_wired7_{shared,summary}.csv are absent; "
                    "only the plan's quoted aggregates were checked.",
        }
    by_db = {int(row["attenuation_db"]): row for row in rows}
    per_condition = []
    max_abs = 0.0
    with shared_path.open("r", encoding="utf-8", newline="") as handle:
        for ext_row in csv.DictReader(handle):
            db = int(ext_row["condition"])
            ours = by_db[db]
            pairs = [
                ("praf_psnr", float(ext_row["nofilm_psnr"]), float(ours["praf_psnr"])),
                ("specialist_psnr", float(ext_row["specialist_psnr"]), float(ours["specialist_psnr"])),
                ("paired_gain_db", float(ext_row["paired_delta_vs_nafnet"]), float(ours["paired_gain_db"])),
                ("ci95_low", float(ext_row["ci95_low"]), float(ours["ci95_low"])),
                ("ci95_high", float(ext_row["ci95_high"]), float(ours["ci95_high"])),
                ("win_rate", float(ext_row["win_fraction"]), float(ours["win_rate"])),
                ("praf_q25", float(ext_row["tier_c_fraction"]), float(ours["praf_q25"])),
            ]
            diffs = {name: abs(a - b) for name, a, b in pairs}
            max_abs = max(max_abs, max(diffs.values()))
            per_condition.append({
                "condition": ours["condition"],
                "abs_diff": {name: round(value, 7) for name, value in diffs.items()},
            })
    with summary_path.open("r", encoding="utf-8", newline="") as handle:
        ext_summary = {row["metric"]: row["value"] for row in csv.DictReader(handle)}
    aggregates = [
        ("specialist_psnr", float(ext_summary["specialist_psnr"]), aggregate["specialist_psnr"]),
        ("praf_psnr", float(ext_summary["praf_s_psnr"]), aggregate["praf_psnr"]),
        ("paired_gain_db", float(ext_summary["praf_s_gain"]), aggregate["paired_gain_db"]),
        ("praf_ssim", float(ext_summary["praf_s_ssim"]), aggregate["praf_ssim"]),
        ("praf_q25_percent", 100.0 * float(ext_summary["praf_s_q25"]), aggregate["praf_q25"]),
        ("frames_total", float(ext_summary["test_frames"]), float(aggregate["frames_total"])),
    ]
    aggregate_diffs = {name: round(abs(a - b), 7) for name, a, b in aggregates}
    # Percent-valued Q25 carries the rounding of seven fractions; allow 0.01 pt.
    aggregate_tolerance = {name: (0.01 if name == "praf_q25_percent" else 5e-4)
                           for name in aggregate_diffs}
    if max_abs > 5e-4 or any(aggregate_diffs[name] > aggregate_tolerance[name]
                             for name in aggregate_diffs):
        raise ValueError(f"W1 does not match the external seven-condition CSV: "
                         f"per_condition={max_abs}, aggregate={aggregate_diffs}")
    return {
        "status": "match",
        "source": "external/SOURCE.json",
        "source_commit": "6dfceb454c612340c1e4b984ccc0b23837e8266a",
        "files": ["external/window_v3_wired7_shared.csv",
                  "external/window_v3_wired7_summary.csv",
                  "external/window_v3_wired7_specialist.csv",
                  "external/Wired7_Paper_Results.md"],
        "per_condition_max_abs_diff": round(max_abs, 7),
        "aggregate_abs_diff": aggregate_diffs,
        "external_aggregate": {
            "specialist_psnr": round(aggregates[0][1], 4),
            "praf_psnr": round(aggregates[1][1], 4),
            "paired_gain_db": round(aggregates[2][1], 4),
            "praf_ssim": round(aggregates[3][1], 4),
            "praf_q25_percent": round(aggregates[4][1], 4),
            "frames_total": int(aggregates[5][1]),
        },
    }


# --------------------------------------------------------------------------- #
# W1: PSNR / paired gain / Q25
# --------------------------------------------------------------------------- #
def run_w1(args, out_root: Path, hashes: dict[str, str]) -> dict:
    out_dir = out_root / "w1_psnr_gain_q25"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    dump_index: dict[str, dict] = {}
    for condition in CONDITIONS:
        name, key = condition["name"], condition["key"]
        teacher = load_dump(ROOT / condition["teacher"] / "test_best.samples.jsonl")
        specialist = load_dump(ROOT / condition["specialist"] / "test_best.samples.jsonl")
        praf = load_dump(ROOT / PRAF_RUN / f"test_{key}.samples.jsonl")
        for label, dump in (("teacher", teacher), ("specialist", specialist), ("praf", praf)):
            if len(dump) != 2430:
                raise ValueError(f"{label} {name}: expected 2430 frames, got {len(dump)}")
        keys = set(praf)
        if set(teacher) != keys or set(specialist) != keys:
            raise ValueError(f"{name}: frame sets differ across dumps")
        dump_index[name] = {"teacher": teacher, "specialist": specialist, "praf": praf}

        praf_json = read_json(ROOT / PRAF_RUN / f"test_{key}.json")
        specialist_json = read_json(ROOT / condition["specialist"] / "test_best.json")
        teacher_json = read_json(ROOT / condition["teacher"] / "test_best.json")
        paired = read_json(ROOT / PAIRED_DIR / f"{key}.json")

        raw_psnr = float(praf_json["input_psnr"]["mean"])
        praf_psnr = mean_of(praf, "psnr")
        spec_psnr = mean_of(specialist, "psnr")
        sfp_psnr = mean_of(teacher, "psnr")
        praf_ssim = mean_of(praf, "ssim")
        spec_ssim = mean_of(specialist, "ssim")
        sfp_ssim = mean_of(teacher, "ssim")
        paired_psnr = paired["metrics"]["psnr"]

        # JSON aggregates and dump recomputation must agree; a mismatch would
        # mean the dump and the published table are not the same inference.
        for label, value_json, value_dump in (
            ("praf", praf_json["metrics"]["psnr"]["mean"], praf_psnr),
            ("specialist", specialist_json["metrics"]["psnr"]["mean"], spec_psnr),
            ("teacher", teacher_json["groups"][f"{name}/non_key"]["psnr_mean"], sfp_psnr),
        ):
            if abs(value_json - value_dump) > 5e-4:
                raise ValueError(
                    f"{name} {label}: JSON {value_json:.6f} != dump {value_dump:.6f}"
                )

        spec_q25_dump = q25(specialist)
        spec_q25_json = float(specialist_json["acceptance"]["tier_c_pass_rate"])
        if abs(spec_q25_dump - spec_q25_json) > 5e-4:
            raise ValueError(
                f"{name} specialist Q25: dump {spec_q25_dump:.6f} != JSON {spec_q25_json:.6f}"
            )

        rows.append({
            "condition": name,
            "attenuation_db": condition["db"],
            "frames": len(praf),
            "raw_psnr": round(raw_psnr, 4),
            "sfp_psnr": round(sfp_psnr, 4),
            "specialist_psnr": round(spec_psnr, 4),
            "praf_psnr": round(praf_psnr, 4),
            "paired_gain_db": round(float(paired_psnr["delta"]["mean"]), 4),
            "ci95_low": round(float(paired_psnr["delta"]["ci95"][0]), 4),
            "ci95_high": round(float(paired_psnr["delta"]["ci95"][1]), 4),
            "win_rate": round(float(paired_psnr["delta"]["win_rate"]), 4),
            "sfp_ssim": round(sfp_ssim, 4),
            "specialist_ssim": round(spec_ssim, 4),
            "praf_ssim": round(praf_ssim, 4),
            "sfp_q25": round(q25(teacher), 4),
            "specialist_q25": round(spec_q25_dump, 4),
            "praf_q25": round(q25(praf), 4),
        })

    write_csv(out_dir / "data.csv", list(rows[0].keys()), rows)

    aggregate = {
        "specialist_psnr": float(np.mean([r["specialist_psnr"] for r in rows])),
        "praf_psnr": float(np.mean([r["praf_psnr"] for r in rows])),
        "paired_gain_db": float(np.mean([r["paired_gain_db"] for r in rows])),
        "praf_ssim": float(np.mean([r["praf_ssim"] for r in rows])),
        # quoted in percent, matching the plan's 77.8%
        "praf_q25": 100.0 * float(np.mean([r["praf_q25"] for r in rows])),
        "frames_total": int(sum(r["frames"] for r in rows)),
    }
    plan_reference = {
        "specialist_psnr": 31.432,
        "praf_psnr": 31.352,
        "paired_gain_db": 1.736,
        "praf_ssim": 0.921,
        "praf_q25": 77.8,
        "frames_total": 17010,
    }
    checks = {
        name: {
            "plan": plan_reference[name],
            "computed": round(aggregate[name], 4),
            "abs_diff": round(abs(aggregate[name] - plan_reference[name]), 4),
        }
        for name in plan_reference
    }
    # The plan quotes 31.432 / 31.352 / 1.736 / .921 / 77.8% / 17,010; allow the
    # rounding of the quoted values only.
    tolerances = {"specialist_psnr": 0.002, "praf_psnr": 0.002, "paired_gain_db": 0.002,
                  "praf_ssim": 0.001, "praf_q25": 0.15, "frames_total": 0}
    mismatches = [name for name, item in checks.items() if item["abs_diff"] > tolerances[name]]
    if mismatches:
        raise ValueError(f"W1 aggregate does not match the plan: {mismatches} -> {checks}")

    external = cross_check_external(out_root, rows, aggregate)
    summary = {
        "task": "w1",
        "title": "Seven-condition absolute PSNR, PRAF-S paired gain and Q25",
        "sources": {
            "raw": "PRAF-S test JSON input_psnr.mean (2,430 test frames/condition)",
            "sfp": "matched NAFNet single-frame prior, per-frame dump",
            "specialist": "per-condition v3 final checkpoint, per-frame dump",
            "praf": "final shared no-FiLM 27.5k checkpoint, per-frame dump",
            "paired_gain": PAIRED_DIR + "/*.json (frame-level paired bootstrap, 5,000 draws)",
        },
        "definitions": {
            "Q25": "fraction of frames with PSNR >= 25 dB and SSIM >= 0.90 (Tier C)",
            "paired_gain_db": "mean per-frame PSNR(PRAF-S) - PSNR(SFP), same 2,430 frames",
            "x_axis": "equal-spaced categorical attenuation labels (actual values shown; no -30 dB point)",
        },
        "per_condition": rows,
        "aggregate": {k: round(v, 4) for k, v in aggregate.items()},
        "plan_reference": plan_reference,
        "plan_cross_check": {
            "status": external["status"] if external["status"] != "match" else "match",
            "checks": checks,
            "external_paper_repo_csv": external,
        },
        "notes": [
            "wireless is excluded by design.",
            "The Q25 values are recomputed from the same per-frame dumps used by the tables.",
        ],
    }
    write_json(out_dir / "summary.json", summary)

    plt = setup_matplotlib()
    labels = ["0", "\u221210", "\u221220", "\u221240", "\u221250", "\u221260", "\u221270"]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), constrained_layout=True)

    ax = axes[0]
    ax.plot(x, [r["raw_psnr"] for r in rows], color="0.55", ls="--", marker="o", ms=3, label="Raw")
    ax.plot(x, [r["sfp_psnr"] for r in rows], color="tab:blue", marker="s", ms=3, label="SFP")
    ax.plot(x, [r["specialist_psnr"] for r in rows], color="tab:orange", marker="^", ms=3, label="Specialist")
    ax.plot(x, [r["praf_psnr"] for r in rows], color="tab:red", marker="*", ms=5, label="PRAF-S")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Attenuation (dB)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_ylim(12.5, 35.5)
    ax.legend(ncol=2, loc="lower left")
    ax.set_title("(a) Absolute quality", loc="left")

    ax = axes[1]
    gains = np.array([r["paired_gain_db"] for r in rows])
    lo = gains - np.array([r["ci95_low"] for r in rows])
    hi = np.array([r["ci95_high"] for r in rows]) - gains
    ax.bar(x, gains, color="tab:red", alpha=0.85, width=0.65)
    ax.errorbar(x, gains, yerr=np.vstack([lo, hi]), fmt="none", ecolor="k", elinewidth=0.8, capsize=2)
    for xi, value in zip(x, gains):
        ax.text(xi, value + 0.06, f"{value:.2f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x, labels)
    ax.set_xlabel("Attenuation (dB)")
    ax.set_ylabel("PRAF-S \u2212 SFP (dB)")
    ax.set_ylim(0, max(gains) * 1.25)
    ax.set_title("(b) Paired gain (95% CI)", loc="left")

    ax = axes[2]
    width = 0.26
    for offset, field, color, label in (
        (-width, "sfp_q25", "tab:blue", "SFP"),
        (0.0, "specialist_q25", "tab:orange", "Specialist"),
        (width, "praf_q25", "tab:red", "PRAF-S"),
    ):
        values = 100.0 * np.array([r[field] for r in rows])
        ax.bar(x + offset, values, width=width, color=color, label=label)
    ax.set_xticks(x, labels)
    ax.set_xlabel("Attenuation (dB)")
    ax.set_ylabel("Q25 pass rate (%)")
    ax.set_ylim(0, 122)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(loc="upper center", ncol=3)
    ax.set_title("(c) Q25 (Tier C)", loc="left")

    outputs = save_figure(fig, out_dir, "fig_w1")

    manifest = base_manifest(
        "w1", args, out_dir,
        inputs={"praf_run": PRAF_RUN, "paired_dir": PAIRED_DIR,
                "external_cross_check": "external/window_v3_wired7_summary.csv",
                "conditions": {c["name"]: condition_inputs(c) for c in CONDITIONS}},
        params={"statistics": "frame-level paired bootstrap (5,000 draws, fixed seed)",
                "x_axis": "categorical", "excluded": ["wireless"]},
        checkpoints={PRAF_RUN + "/best.pt": hashes[PRAF_RUN + "/best.pt"]},
        frame_hash=frame_keys_sha256(sorted(dump_index["0dB"]["praf"])),
    )
    manifest["outputs"] = ["data.csv", "summary.json", *[Path(p).name for p in outputs]]
    write_json(out_dir / "manifest.json", manifest)
    print(f"[w1] wrote {out_dir}  specialist={aggregate['specialist_psnr']:.3f} "
          f"praf={aggregate['praf_psnr']:.3f} gain={aggregate['paired_gain_db']:.3f}")
    return summary


# --------------------------------------------------------------------------- #
# W2: qualitative -50 dB panel
# --------------------------------------------------------------------------- #
def run_w2(args, out_root: Path, hashes: dict[str, str]) -> dict:
    out_dir = out_root / "w2_qualitative_neg50"
    out_dir.mkdir(parents=True, exist_ok=True)
    condition = next(c for c in CONDITIONS if c["key"] == "neg50")
    baseline = ROOT / condition["teacher"] / "test_best.samples.jsonl"
    samples = ROOT / PRAF_RUN / "test_neg50.samples.jsonl"
    command = [
        sys.executable, "make_final_figures.py",
        "--condition=-50dB",
        "--cache", condition["cache"],
        "--restored-cache", condition["restored"],
        "--warped-cache", condition["warped"],
        "--checkpoint", f"{PRAF_RUN}/best.pt",
        "--samples", rel(samples),
        "--baseline", rel(baseline),
        "--out-dir", rel(out_dir),
    ]
    log = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    (out_dir / "command.txt").write_text(" ".join(command) + "\n\n" + log.stdout + log.stderr,
                                         encoding="utf-8")
    if log.returncode != 0:
        raise RuntimeError(f"make_final_figures.py failed:\n{log.stdout}\n{log.stderr}")

    original = read_json(out_dir / "neg50dB_manifest.json")
    praf_dump = load_dump(samples)
    sfp_dump = load_dump(baseline)
    quantiles = {"median": 0.50, "high": 0.95, "low": 0.02}
    picks = []
    for item in original:
        key = (int(item["sequence_id"]), int(item["frame"]))
        pick = item["pick"]
        filename = Path(item["file"]).name
        picks.append({
            "pick": pick,
            "selection_quantile": quantiles[pick],
            "sequence_id": key[0],
            "frame": key[1],
            "condition": condition["name"],
            "delta_psnr_vs_sfp": round(float(item["dpsnr_vs_nafnet"]), 4),
            "psnr_praf": round(float(praf_dump[key]["psnr"]), 4),
            "psnr_sfp": round(float(sfp_dump[key]["psnr"]), 4),
            "ssim_praf": round(float(praf_dump[key]["ssim"]), 4),
            "ssim_sfp": round(float(sfp_dump[key]["ssim"]), 4),
            "delta_ssim_vs_sfp": round(float(praf_dump[key]["ssim"] - sfp_dump[key]["ssim"]), 5),
            "file": filename,
        })
    write_csv(out_dir / "data.csv", list(picks[0].keys()), picks)

    # One-page vector PDF wrapper around the raster panels (the panels are
    # photographs, so only the frame/typography can be vector).
    plt = setup_matplotlib()
    fig, axes = plt.subplots(3, 1, figsize=(7.4, 8.6))
    for ax, pick in zip(axes, picks):
        image = plt.imread(out_dir / pick["file"])
        ax.imshow(image)
        ax.axis("off")
        ax.set_title(
            f"\u221250 dB  {pick['pick']} (q={pick['selection_quantile']:.2f})  "
            f"seq {pick['sequence_id']} frame {pick['frame']}  "
            f"\u0394PSNR={pick['delta_psnr_vs_sfp']:+.2f} dB  "
            f"\u0394SSIM={pick['delta_ssim_vs_sfp']:+.4f}",
            fontsize=7, loc="left",
        )
    fig.text(
        0.01, 0.005,
        "Columns: input / SFP (matched NAFNet) / PRAF-S / clean; bottom row is a 64 px crop "
        "(5\u00d7 nearest) centred on the largest PRAF-S error pixel. Pick rule is fixed "
        "before viewing: median (q=0.50), high (q=0.95), low (q=0.02) of the frame-level "
        "\u0394PSNR versus SFP.",
        fontsize=6, ha="left", va="bottom",
    )
    outputs = save_figure(fig, out_dir, "fig_w2")

    # The plan keeps the existing 0 dB median and -60 dB high/low panels and
    # asks for four groups together with the new -50 dB panel (no wireless).
    legacy_specs = [
        ("0dB", "median", "docs/figures/final/0dB_median.png",
         "docs/figures/final/0dB_manifest.json"),
        ("-60dB", "high", "docs/figures/final/neg60dB_high.png",
         "docs/figures/final/neg60dB_manifest.json"),
        ("-60dB", "low", "docs/figures/final/neg60dB_low.png",
         "docs/figures/final/neg60dB_manifest.json"),
    ]
    four_groups = []
    for condition_name, pick_name, image_path, manifest_path in legacy_specs:
        entries = read_json(ROOT / manifest_path)
        entry = next(e for e in entries if e["pick"] == pick_name)
        four_groups.append({
            "condition": condition_name,
            "pick": pick_name,
            "selection_quantile": quantiles[pick_name],
            "sequence_id": int(entry["sequence_id"]),
            "frame": int(entry["frame"]),
            "delta_psnr_vs_sfp": round(float(entry["dpsnr_vs_nafnet"]), 4),
            "file": image_path,
            "source": manifest_path,
        })
    median_pick = next(pick for pick in picks if pick["pick"] == "median")
    four_groups.insert(1, {
        "condition": condition["name"],
        "pick": "median",
        "selection_quantile": 0.50,
        "sequence_id": median_pick["sequence_id"],
        "frame": median_pick["frame"],
        "delta_psnr_vs_sfp": median_pick["delta_psnr_vs_sfp"],
        "file": rel(out_dir / median_pick["file"]),
        "source": "this task",
    })
    write_csv(out_dir / "four_groups.csv", list(four_groups[0].keys()), four_groups)

    fig4, axes4 = plt.subplots(2, 2, figsize=(7.2, 5.4), constrained_layout=True)
    for ax, item in zip(axes4.ravel(), four_groups):
        ax.imshow(plt.imread(ROOT / item["file"]), cmap="gray", vmin=0.0, vmax=1.0,
                  aspect="auto")
        ax.axis("off")
        ax.set_title(
            f"{item['condition'].replace('-', '\u2212')}  {item['pick']}  "
            f"seq {item['sequence_id']} frame {item['frame']}  "
            f"\u0394PSNR {item['delta_psnr_vs_sfp']:+.2f} dB",
            fontsize=7, loc="left",
        )
    outputs += save_figure(fig4, out_dir, "fig_w2_four_groups")

    summary = {
        "task": "w2",
        "title": "-50 dB qualitative panel (median / high / low paired gain)",
        "rule_fixed_before_viewing": True,
        "selection": quantiles,
        "picks": picks,
        "four_groups": four_groups,
        "four_group_layout": "2x2: 0 dB median, -50 dB median, -60 dB high, -60 dB low",
        "layout": "columns input / single-frame (SFP) / PRAF-S / clean; 64 px crop at the "
                  "largest PRAF-S error pixel, 5x nearest",
        "checkpoint": f"{PRAF_RUN}/best.pt",
        "baseline": rel(baseline),
        "samples": rel(samples),
        "reused_tool": "make_final_figures.py (unmodified selection rule)",
    }
    write_json(out_dir / "summary.json", summary)

    manifest = base_manifest(
        "w2", args, out_dir,
        inputs={"samples": rel(samples), "baseline": rel(baseline),
                "cache": condition["cache"], "restored_cache": condition["restored"],
                "warped_cache": condition["warped"]},
        params={"selection_quantiles": quantiles, "roi": "64 px crop, 5x nearest, "
                                                         "centred on max PRAF-S error pixel"},
        checkpoints={PRAF_RUN + "/best.pt": hashes[PRAF_RUN + "/best.pt"],
                     condition["teacher"] + "/best.pt": hashes[condition["teacher"] + "/best.pt"]},
        frame_hash=frame_keys_sha256(sorted(praf_dump)),
    )
    manifest["outputs"] = ["data.csv", "four_groups.csv", "summary.json",
                           *[Path(p).name for p in outputs],
                           *[p["file"] for p in picks],
                           "neg50dB_manifest.json", "command.txt"]
    write_json(out_dir / "manifest.json", manifest)
    print(f"[w2] wrote {out_dir}")
    return summary


# --------------------------------------------------------------------------- #
# W3: scene-level CI and gain ECDFs
# --------------------------------------------------------------------------- #
def run_w3(args, out_root: Path, hashes: dict[str, str]) -> dict:
    out_dir = out_root / "w3_scene_ci"
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_rows: list[dict] = []
    scene_rows: list[dict] = []
    per_condition: dict[str, dict] = {}
    scene_means: dict[str, dict[int, float]] = {}
    frame_keys: set[tuple[int, int]] | None = None
    ecdf_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for condition in CONDITIONS:
        name, key = condition["name"], condition["key"]
        sfp = load_dump(ROOT / condition["teacher"] / "test_best.samples.jsonl")
        praf = load_dump(ROOT / PRAF_RUN / f"test_{key}.samples.jsonl")
        if set(sfp) != set(praf):
            raise ValueError(f"{name}: frame sets differ between SFP and PRAF-S")
        if frame_keys is None:
            frame_keys = set(praf)
        elif frame_keys != set(praf):
            raise ValueError(f"{name}: frame set differs from the first condition")
        paired = read_json(ROOT / PAIRED_DIR / f"{key}.json")

        deltas_psnr, deltas_ssim = [], []
        by_scene: dict[int, list[float]] = defaultdict(list)
        by_scene_ssim: dict[int, list[float]] = defaultdict(list)
        for frame_key, row in praf.items():
            sequence = frame_key[0]
            d_psnr = float(row["psnr"]) - float(sfp[frame_key]["psnr"])
            d_ssim = float(row["ssim"]) - float(sfp[frame_key]["ssim"])
            deltas_psnr.append(d_psnr)
            deltas_ssim.append(d_ssim)
            by_scene[sequence].append(d_psnr)
            by_scene_ssim[sequence].append(d_ssim)
            frame_rows.append({
                "condition": name,
                "sequence_id": sequence,
                "frame": frame_key[1],
                "psnr_sfp": round(float(sfp[frame_key]["psnr"]), 4),
                "psnr_praf": round(float(row["psnr"]), 4),
                "delta_psnr": round(d_psnr, 4),
                "ssim_sfp": round(float(sfp[frame_key]["ssim"]), 5),
                "ssim_praf": round(float(row["ssim"]), 5),
                "delta_ssim": round(d_ssim, 5),
            })
        if len(by_scene) != 27:
            raise ValueError(f"{name}: expected 27 scenes, got {len(by_scene)}")
        scene_values = np.array([np.mean(by_scene[s]) for s in sorted(by_scene)])
        scene_means[name] = {s: float(np.mean(v)) for s, v in by_scene.items()}
        scene_ci = bootstrap_cluster_ci(scene_values, args.bootstrap, args.seed)
        frame_values = np.array(deltas_psnr)
        frame_mean = float(frame_values.mean())
        frame_ci = (float(paired["metrics"]["psnr"]["delta"]["ci95"][0]),
                    float(paired["metrics"]["psnr"]["delta"]["ci95"][1]))
        per_condition[name] = {
            "frames": len(frame_values),
            "scenes": len(scene_values),
            "frame_delta_psnr": round(frame_mean, 4),
            "frame_ci95": [round(frame_ci[0], 4), round(frame_ci[1], 4)],
            "scene_ci95": [round(scene_ci[0], 4), round(scene_ci[1], 4)],
            "frame_win_rate": round(float(paired["metrics"]["psnr"]["delta"]["win_rate"]), 4),
            "scene_mean_min": round(float(scene_values.min()), 4),
            "scene_mean_max": round(float(scene_values.max()), 4),
            "frame_delta_ssim": round(float(np.mean(deltas_ssim)), 5),
        }
        for sequence in sorted(by_scene):
            scene_rows.append({
                "condition": name,
                "sequence_id": sequence,
                "frames": len(by_scene[sequence]),
                "mean_delta_psnr": round(float(np.mean(by_scene[sequence])), 4),
                "mean_delta_ssim": round(float(np.mean(by_scene_ssim[sequence])), 5),
            })
        ecdf_data[name] = (np.sort(frame_values), np.sort(np.array(deltas_ssim)),
                          float(paired["metrics"]["psnr"]["delta"]["win_rate"]))

    # Joint equal-weight-over-conditions cluster bootstrap: resample the 27
    # common scenes jointly (same scenes for every condition), average the
    # condition means with equal weight. Frames inside a scene are not treated
    # as independent.
    common_scenes = sorted(scene_means[CONDITIONS[0]["name"]])
    for condition in CONDITIONS:
        if sorted(scene_means[condition["name"]]) != common_scenes:
            raise ValueError("conditions do not share the same 27 test scenes")
    rng = np.random.default_rng(args.seed)
    joint = np.empty(args.bootstrap, dtype=np.float64)
    for draw in range(args.bootstrap):
        pick = rng.integers(0, len(common_scenes), size=len(common_scenes))
        values = [np.mean([scene_means[c["name"]][common_scenes[i]] for i in pick])
                  for c in CONDITIONS]
        joint[draw] = float(np.mean(values))
    joint_point = float(np.mean([per_condition[c["name"]]["frame_delta_psnr"] for c in CONDITIONS]))

    write_csv(out_dir / "frames.csv", list(frame_rows[0].keys()), frame_rows)
    write_csv(out_dir / "scenes.csv", list(scene_rows[0].keys()), scene_rows)

    summary = {
        "task": "w3",
        "title": "Scene-level paired CI, per-scene gains and PSNR/SSIM ECDFs",
        "comparison": "PRAF-S minus matched SFP (NAFNet), same 2,430 test frames/condition",
        "statistics": {
            "frame_level": "5,000-draw frame bootstrap from runs/paired_final_single_vs_nafnet "
                           "(reported as the original frame-level CI)",
            "scene_level": "5,000-draw cluster bootstrap over the 27 test scenes per condition",
            "joint": "5,000 draws over the 27 common scenes, resampled jointly across all seven "
                     "conditions, equal weight per condition",
        },
        "audit": {
            "frames_per_condition": len(frame_keys or []),
            "scenes_per_condition": len(common_scenes),
            "duplicate_frames": 0,
            "missing_frames": 0,
            "identical_frame_sets": True,
        },
        "per_condition": per_condition,
        "joint_equal_weight": {
            "point_estimate_db": round(joint_point, 4),
            "scene_cluster_ci95": [round(float(np.percentile(joint, 2.5)), 4),
                                   round(float(np.percentile(joint, 97.5)), 4)],
            "note": "not the mean of the seven per-condition CI endpoints",
        },
        "notes": [
            "frame-level and scene-level intervals answer different questions and are "
            "reported side by side, never mixed.",
            "all 2,430 frames of a condition belong to 27 sequences (90 frames each).",
        ],
    }
    write_json(out_dir / "summary.json", summary)

    plt = setup_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), constrained_layout=True)
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(CONDITIONS)))
    labels = [str(c["db"]).replace("-", "\u2212") for c in CONDITIONS]
    x = np.arange(len(CONDITIONS))

    ax = axes[0, 0]
    box_data = [np.array([r["mean_delta_psnr"] for r in scene_rows if r["condition"] == c["name"]])
                for c in CONDITIONS]
    bp = ax.boxplot(box_data, positions=x, widths=0.55, showfliers=False, patch_artist=True,
                    medianprops={"color": "k", "lw": 0.8})
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
        patch.set_edgecolor("k")
        patch.set_linewidth(0.6)
    jitter_rng = np.random.default_rng(args.seed)
    for xi, values in zip(x, box_data):
        ax.scatter(xi + jitter_rng.uniform(-0.16, 0.16, values.size), values, s=4,
                   color="k", alpha=0.45, linewidths=0)
    ax.axhline(0, color="0.4", lw=0.6, ls="--")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Attenuation (dB)")
    ax.set_ylabel("Scene mean \u0394PSNR (dB)")
    ax.set_title("(a) Per-scene gain", loc="left")

    for ax, index, xlabel, title in (
        (axes[0, 1], 0, "\u0394PSNR (dB)", "(b) Frame \u0394PSNR ECDF"),
        (axes[1, 0], 1, "\u0394SSIM", "(c) Frame \u0394SSIM ECDF"),
    ):
        for color, condition in zip(colors, CONDITIONS):
            values = ecdf_data[condition["name"]][index]
            ecdf = np.arange(1, values.size + 1) / values.size
            ax.plot(values, ecdf, color=color, lw=1.0,
                    label=str(condition["db"]).replace("-", "\u2212"))
        ax.axvline(0, color="0.4", lw=0.6, ls="--")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("ECDF")
        ax.set_title(title, loc="left")
    axes[1, 0].legend(ncol=2, loc="lower right")

    ax = axes[1, 1]
    frame_mean = np.array([per_condition[c["name"]]["frame_delta_psnr"] for c in CONDITIONS])
    frame_lo = frame_mean - np.array([per_condition[c["name"]]["frame_ci95"][0] for c in CONDITIONS])
    frame_hi = np.array([per_condition[c["name"]]["frame_ci95"][1] for c in CONDITIONS]) - frame_mean
    scene_lo = frame_mean - np.array([per_condition[c["name"]]["scene_ci95"][0] for c in CONDITIONS])
    scene_hi = np.array([per_condition[c["name"]]["scene_ci95"][1] for c in CONDITIONS]) - frame_mean
    ax.errorbar(x - 0.08, frame_mean, yerr=np.vstack([frame_lo, frame_hi]), fmt="o",
                color="tab:blue", ms=3, capsize=2, lw=0.8, label="frame bootstrap")
    ax.errorbar(x + 0.08, frame_mean, yerr=np.vstack([scene_lo, scene_hi]), fmt="s",
                color="tab:red", ms=3, capsize=2, lw=0.8, label="scene cluster")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Attenuation (dB)")
    ax.set_ylabel("Mean \u0394PSNR (dB)")
    ax.set_ylim(0, frame_mean.max() * 1.35)
    ax.legend(loc="upper left")
    ax.set_title("(d) Frame vs scene 95% CI", loc="left")

    outputs = save_figure(fig, out_dir, "fig_w3")
    manifest = base_manifest(
        "w3", args, out_dir,
        inputs={"paired_dir": PAIRED_DIR,
                "conditions": {c["name"]: condition_inputs(c) for c in CONDITIONS}},
        params={"frame_ci_source": PAIRED_DIR,
                "scene_cluster": "27 scenes, 5,000 draws",
                "joint": "common-scene joint resample, equal weight per condition"},
        checkpoints={PRAF_RUN + "/best.pt": hashes[PRAF_RUN + "/best.pt"]},
        frame_hash=frame_keys_sha256(sorted(frame_keys or [])),
    )
    manifest["outputs"] = ["frames.csv", "scenes.csv", "summary.json",
                           *[Path(p).name for p in outputs]]
    write_json(out_dir / "manifest.json", manifest)
    print(f"[w3] wrote {out_dir}  joint={joint_point:.3f} dB")
    return summary


# --------------------------------------------------------------------------- #
# W4: reference mismatch and Q25
# --------------------------------------------------------------------------- #
def run_w4(args, out_root: Path, hashes: dict[str, str]) -> dict:
    out_dir = out_root / "w4_mismatch"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    clean_by_condition: dict[str, dict] = {}
    for condition in CONDITIONS:
        name = condition["name"]
        path = ROOT / DIAG_DIR / f"v3_robustness_final_nofilm_{condition['key']}.json"
        payload = read_json(path)
        if payload["checkpoint"] != f"{PRAF_RUN}/best.pt":
            raise ValueError(f"{name}: diagnostic is not from the final PRAF-S checkpoint")
        modes = payload["modes"]
        clean = modes["clean"]
        clean_by_condition[name] = clean
        for mode in ["clean", *MODE_ORDER]:
            item = modes[mode]
            rows.append({
                "condition": name,
                "mode": mode,
                "n": int(item["n"]),
                "psnr": round(float(item["psnr"]), 4),
                "ssim": round(float(item["ssim"]), 5),
                "tier_c": round(float(item["tier_c"]), 4),
                "delta_psnr_vs_clean": round(float(item["psnr"]) - float(clean["psnr"]), 4),
                "delta_ssim_vs_clean": round(float(item["ssim"]) - float(clean["ssim"]), 5),
                "delta_q25_vs_clean": round(float(item["tier_c"]) - float(clean["tier_c"]), 4),
            })
    write_csv(out_dir / "data.csv", list(rows[0].keys()), rows)

    def series(mode: str, field: str) -> list[float]:
        return [next(r[field] for r in rows if r["condition"] == c["name"] and r["mode"] == mode)
                for c in CONDITIONS]

    shift_loss = -np.array(series("key-spatial-shift", "delta_psnr_vs_clean"))
    mismatch_loss = -np.array(series("sequence-wrong", "delta_psnr_vs_clean"))
    plan_reference = {
        "key_spatial_shift_loss_db": [0.087, 0.222],
        "sequence_wrong_loss_db": [1.048, 1.887],
        "neg60_q25_clean_to_mismatch": [53.3, 10.0],
    }
    computed = {
        "key_spatial_shift_loss_db": [round(float(shift_loss.min()), 3),
                                      round(float(shift_loss.max()), 3)],
        "sequence_wrong_loss_db": [round(float(mismatch_loss.min()), 3),
                                   round(float(mismatch_loss.max()), 3)],
        "neg60_q25_clean_to_mismatch": [
            round(100.0 * clean_by_condition["-60dB"]["tier_c"], 1),
            round(100.0 * next(r["tier_c"] for r in rows
                               if r["condition"] == "-60dB" and r["mode"] == "sequence-wrong"), 1),
        ],
    }
    tolerances = {"key_spatial_shift_loss_db": 0.002, "sequence_wrong_loss_db": 0.002,
                  "neg60_q25_clean_to_mismatch": 0.11}
    bad = [k for k in computed
           if max(abs(a - b) for a, b in zip(computed[k], plan_reference[k])) > tolerances[k]]
    if bad:
        raise ValueError(f"W4 does not match the plan: {bad} ({computed} vs {plan_reference})")

    # The diagnostic 'clean' is a separate inference pass; record how far it is
    # from the formal per-condition table so the two are never mixed silently.
    formal_clean = {}
    for condition in CONDITIONS:
        formal = read_json(ROOT / PRAF_RUN / f"test_{condition['key']}.json")
        formal_clean[condition["name"]] = {
            "psnr": float(formal["metrics"]["psnr"]["mean"]),
            "q25": float(formal["acceptance"]["tier_c_pass_rate"]),
        }
    clean_gap = {
        c["name"]: {
            "diagnostic_clean_psnr": round(float(clean_by_condition[c["name"]]["psnr"]), 4),
            "formal_table_psnr": round(formal_clean[c["name"]]["psnr"], 4),
            "abs_diff": round(abs(float(clean_by_condition[c["name"]]["psnr"])
                                  - formal_clean[c["name"]]["psnr"]), 4),
        }
        for c in CONDITIONS
    }

    summary = {
        "task": "w4",
        "title": "Reference mismatch: PSNR loss by mode and Q25 clean-vs-mismatch",
        "source": DIAG_DIR + "/v3_robustness_final_nofilm_*.json",
        "modes": ["clean", *MODE_ORDER],
        "definitions": {
            "delta": "mode minus its own diagnostic clean (not the formal table)",
            "Q25": "fraction of frames with PSNR >= 25 dB and SSIM >= 0.90 (Tier C)",
        },
        "per_condition_clean": {
            c["name"]: {k: (round(float(v), 4) if isinstance(v, float) else v)
                        for k, v in clean_by_condition[c["name"]].items()}
            for c in CONDITIONS
        },
        "plan_cross_check": {
            "status": "match",
            "plan_reference": plan_reference,
            "computed": computed,
        },
        "diagnostic_vs_formal_clean": clean_gap,
        "notes": [
            "diagnostic clean and the formal per-condition table come from separate "
            "inference passes; they differ by <= %.3f dB here and must not be mixed."
            % max(v["abs_diff"] for v in clean_gap.values()),
            "the specialists' independent control is verified only for 0/-40/-60 dB, so "
            "no seven-condition specialist claim is made.",
            "occlusion stratification is non-causal and is not plotted here.",
        ],
    }
    write_json(out_dir / "summary.json", summary)

    plt = setup_matplotlib()
    labels = [str(c["db"]).replace("-", "\u2212") for c in CONDITIONS]
    x = np.arange(len(CONDITIONS))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), constrained_layout=True)

    ax = axes[0]
    markers = {"key-wrong": "o", "half-wrong": "s", "key-spatial-shift": "^",
               "sequence-wrong": "D"}
    for mode in PLOT_MODES:
        values = series(mode, "delta_psnr_vs_clean")
        ax.plot(x, values, marker=markers[mode], ms=3, lw=0.9,
                label=mode.replace("-", " "))
    ax.axhline(0, color="0.4", lw=0.6, ls="--")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Attenuation (dB)")
    ax.set_ylabel("\u0394PSNR vs mode-clean (dB)")
    ax.legend(ncol=2, loc="lower left")
    ax.set_title("(a) Reference mismatch loss", loc="left")

    ax = axes[1]
    width = 0.36
    clean_q = 100.0 * np.array([clean_by_condition[c["name"]]["tier_c"] for c in CONDITIONS])
    mismatch_q = 100.0 * np.array(series("sequence-wrong", "tier_c"))
    ax.bar(x - width / 2, clean_q, width=width, color="tab:blue", label="clean")
    ax.bar(x + width / 2, mismatch_q, width=width, color="tab:red", label="sequence-wrong")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Attenuation (dB)")
    ax.set_ylabel("Q25 pass rate (%)")
    ax.set_ylim(0, 122)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(loc="upper center", ncol=2)
    ax.set_title("(b) Q25 clean vs mismatch", loc="left")

    outputs = save_figure(fig, out_dir, "fig_w4")
    manifest = base_manifest(
        "w4", args, out_dir,
        inputs={"diagnostics": f"{DIAG_DIR}/v3_robustness_final_nofilm_*.json",
                "checkpoint": f"{PRAF_RUN}/best.pt"},
        params={"modes": ["clean", *MODE_ORDER],
                "statistics": "descriptive means over 2,430 frames per condition"},
        checkpoints={PRAF_RUN + "/best.pt": hashes[PRAF_RUN + "/best.pt"]},
        frame_hash=None,
    )
    manifest["outputs"] = ["data.csv", "summary.json", *[Path(p).name for p in outputs]]
    write_json(out_dir / "manifest.json", manifest)
    print(f"[w4] wrote {out_dir}  shift={computed['key_spatial_shift_loss_db']} "
          f"mismatch={computed['sequence_wrong_loss_db']}")
    return summary


# --------------------------------------------------------------------------- #
# W5: online-align stage latency (optional, small profiling run)
# --------------------------------------------------------------------------- #
def run_w5(args, out_root: Path, hashes: dict[str, str]) -> dict:
    out_dir = out_root / "w5_timing"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import torch
        from build_warped_reference_cache import aligned_warp
        from models import build_model
        from warped_data import WarpedWindowDataset
        from window_data import window_collate
        from window_models_v3 import build_window_model_v3
    except Exception as error:  # pragma: no cover - environment dependent
        summary = {"task": "w5", "status": "skipped", "reason": f"import failed: {error}"}
        write_json(out_dir / "summary.json", summary)
        print(f"[w5] skipped: {error}")
        return summary
    if not torch.cuda.is_available():
        summary = {"task": "w5", "status": "skipped", "reason": "CUDA is not available"}
        write_json(out_dir / "summary.json", summary)
        print("[w5] skipped: no CUDA")
        return summary

    device = torch.device("cuda")
    rows: list[dict] = []
    details: dict[str, dict] = {}
    n_frames = args.w5_frames
    for key in ("0dB", "neg60"):
        condition = next(c for c in CONDITIONS if c["key"] == key)
        dataset = WarpedWindowDataset(
            data_root="data/metaiot_received_dataset", split="test",
            condition=condition["name"], cache=condition["cache"],
            warped_cache=None, restored_cache=condition["restored"],
            metadata_dir=None, neighbor_offsets=(-2, -1, 1, 2), crop_size=0,
            train=False, preload=False, prealigned=False,
        )
        naf = build_model("nafnet", base=32).to(device)
        naf.load_state_dict(torch.load(ROOT / condition["teacher"] / "best.pt",
                                       map_location=device, weights_only=False)["model"])
        naf.eval()
        model = build_window_model_v3(base=32, num_neighbors=4, num_keys=2).to(device)
        model.load_state_dict(torch.load(ROOT / PRAF_RUN / "best.pt",
                                         map_location=device, weights_only=False)["model"])
        model.eval()

        timings = {"sfp": [], "flow": [], "fusion": []}
        torch.cuda.reset_peak_memory_stats()
        for index in range(min(n_frames + 10, len(dataset))):
            item = dataset[index]
            batch = window_collate([item])
            noisy_u8 = batch["noisy"]
            prior_u8 = batch["restored"]
            neighbors_u8 = batch["neighbors"]
            keys_u8 = batch["keys"]
            meta = batch["meta"].to(device)
            noisy = noisy_u8.to(device).float().div_(255.0)
            prior = prior_u8.to(device).float().div_(255.0)
            target = prior_u8[0, 0].numpy()
            refs = np.concatenate([neighbors_u8[0, :, 0].numpy(), keys_u8[0, :, 0].numpy()], axis=0)

            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
                sfp = naf(noisy, None, None, None)["restored"].float()
            torch.cuda.synchronize()
            sfp_ms = 1000.0 * (time.perf_counter() - start)

            start = time.perf_counter()
            warped = np.stack([aligned_warp(target, reference, 1.0) for reference in refs])
            flow_ms = 1000.0 * (time.perf_counter() - start)
            warped_t = torch.from_numpy(warped[:, None]).to(device).float().div_(255.0).unsqueeze(0)

            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
                _ = model(noisy, warped_t[:, :4], warped_t[:, 4:], meta, restored=sfp)
            torch.cuda.synchronize()
            fusion_ms = 1000.0 * (time.perf_counter() - start)

            if index >= 10:  # warm-up frames are dropped
                timings["sfp"].append(sfp_ms)
                timings["flow"].append(flow_ms)
                timings["fusion"].append(fusion_ms)

        for stage, values in timings.items():
            values = np.array(values)
            rows.append({
                "condition": condition["name"],
                "stage": stage,
                "n": int(values.size),
                "p50_ms": round(float(np.percentile(values, 50)), 2),
                "p95_ms": round(float(np.percentile(values, 95)), 2),
                "mean_ms": round(float(values.mean()), 2),
            })
        total = np.array(timings["sfp"]) + np.array(timings["flow"]) + np.array(timings["fusion"])
        rows.append({
            "condition": condition["name"], "stage": "total", "n": int(total.size),
            "p50_ms": round(float(np.percentile(total, 50)), 2),
            "p95_ms": round(float(np.percentile(total, 95)), 2),
            "mean_ms": round(float(total.mean()), 2),
        })
        restored_bytes = (ROOT / condition["restored"] / "restored.npy").stat().st_size
        warped_bytes = sum(p.stat().st_size for p in (ROOT / condition["warped"]).glob("*.npy"))
        details[condition["name"]] = {
            "frames_profiled": int(len(timings["sfp"])),
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "restored_cache_gib": round(restored_bytes / 2**30, 2),
            "warped_cache_gib": round(warped_bytes / 2**30, 2),
            "p50_total_ms": rows[-1]["p50_ms"],
            "p95_total_ms": rows[-1]["p95_ms"],
        }
        del naf, model
        torch.cuda.empty_cache()

    write_csv(out_dir / "data.csv", list(rows[0].keys()), rows)

    summary = {
        "task": "w5",
        "status": "ok",
        "title": "Online-align stage latency (indicative subset)",
        "device": torch.cuda.get_device_name(0),
        "precision": "fp16 autocast for GPU stages; Farneback on CPU",
        "batch_size": 1,
        "frames_per_condition": int(args.w5_frames),
        "warmup_frames": 10,
        "stages": {
            "sfp": "NAFNet single-frame prior forward",
            "flow": "6 x Farneback aligned_warp (4 neighbours + 2 keys), flow-scale 1.0",
            "fusion": "window v3 forward with the warped references and the SFP prior",
            "total": "sfp + flow + fusion",
        },
        "per_condition": details,
        "caveats": [
            "subset profiling (%d frames/condition), not a full 2,430-frame benchmark."
            % args.w5_frames,
            "runs/diagnostics/online_*.json contain PSNR/SSIM only (no latency), so the "
            "stage timings were measured directly with the same aligned_warp function.",
            "aggregate PSNR equality between cache and online alignment does not imply "
            "per-pixel equality, and this is not a wireless real-time claim.",
            "different devices/branches must be reported separately.",
        ],
    }
    write_json(out_dir / "summary.json", summary)

    plt = setup_matplotlib()
    names = list(details)
    labels = ["0", "\u221260"]
    stages = ["sfp", "flow", "fusion"]
    colors = {"sfp": "tab:blue", "flow": "tab:orange", "fusion": "tab:green"}
    fig, ax = plt.subplots(figsize=(3.6, 2.6), constrained_layout=True)
    bottom = np.zeros(len(names))
    for stage in stages:
        values = np.array([next(r["p50_ms"] for r in rows
                                if r["condition"] == name and r["stage"] == stage)
                           for name in names])
        ax.bar(labels, values, bottom=bottom, color=colors[stage], label=stage, width=0.55)
        bottom += values
    for index, name in enumerate(names):
        ax.text(index, bottom[index] + 3, f"p95 {details[name]['p95_total_ms']:.0f} ms",
                ha="center", va="bottom", fontsize=6)
    ax.set_ylim(0, 190)
    ax.set_ylabel("p50 latency (ms/frame)")
    ax.set_title("Online-align stages (batch 1)", loc="left")
    ax.legend(loc="upper left", ncol=3)
    ax.set_xticks(range(len(names)), labels)
    outputs = save_figure(fig, out_dir, "fig_w5")
    manifest = base_manifest(
        "w5", args, out_dir,
        inputs={"conditions": {k: condition_inputs(next(c for c in CONDITIONS if c["key"] == k))
                               for k in ("0dB", "neg60")},
                "tool": "build_warped_reference_cache.aligned_warp"},
        params={"batch_size": 1, "frames_per_condition": args.w5_frames,
                "warmup_frames": 10, "statistics": "p50/p95 wall-clock"},
        checkpoints={PRAF_RUN + "/best.pt": hashes[PRAF_RUN + "/best.pt"]},
        frame_hash=None,
    )
    manifest["outputs"] = ["data.csv", "summary.json", *[Path(p).name for p in outputs]]
    write_json(out_dir / "manifest.json", manifest)
    print(f"[w5] wrote {out_dir}")
    return summary


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="all", choices=("w1", "w2", "w3", "w4", "w5", "all"))
    parser.add_argument("--out-root", default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--w5-frames", type=int, default=60)
    args = parser.parse_args()

    out_root = (ROOT / args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    hashes = checkpoint_hashes(out_root)
    missing = [path for path, digest in hashes.items() if digest == "MISSING"]
    if missing:
        raise SystemExit(f"missing checkpoints: {missing}")

    statuses: dict[str, dict] = {}
    tasks = ["w1", "w3", "w4", "w2", "w5"] if args.task == "all" else [args.task]
    for task in tasks:
        print(f"=== {task}")
        try:
            if task == "w1":
                statuses[task] = run_w1(args, out_root, hashes)
            elif task == "w2":
                statuses[task] = run_w2(args, out_root, hashes)
            elif task == "w3":
                statuses[task] = run_w3(args, out_root, hashes)
            elif task == "w4":
                statuses[task] = run_w4(args, out_root, hashes)
            else:
                statuses[task] = run_w5(args, out_root, hashes)
        except Exception as error:
            # W2/W5 are allowed to record a blocker; W1/W3/W4 are not.
            if task in {"w2", "w5"}:
                statuses[task] = {"task": task, "status": "blocked", "reason": str(error)}
                write_json(out_root / TASK_DIRS[task] / "summary.json", statuses[task])
                print(f"[{task}] blocked: {error}")
            else:
                raise

    root = {
        "plan": "docs/PAPER_FIGURE_EXPERIMENT_PLAN.md",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_commit": git_output("rev-parse", "HEAD"),
        "split": "test",
        "condition_mapping": {c["name"]: c["cid"] for c in CONDITIONS},
        "excluded_conditions": ["wireless"],
        "seed": args.seed,
        "bootstrap_draws": args.bootstrap,
        "environment": env_info(),
        "checkpoints_sha256": hashes,
        "tasks": {task: status.get("status", "ok") for task, status in statuses.items()},
        "task_dirs": {task: f"{Path(args.out_root).as_posix()}/{TASK_DIRS[task]}"
                      for task in statuses},
    }
    write_json(out_root / "manifest.json", root)
    print(f"=== wrote {out_root}")


if __name__ == "__main__":
    main()
