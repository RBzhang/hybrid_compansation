r"""Write manifest.json + README.md for every paper-figure task directory.

Plan: docs/PAPER_FIGURE_EXPERIMENT_PLAN.md, section "交付".

For each task directory under --root this records the git commit, the exact
checkpoints (with SHA-256), the protocol, the commands that produced the numbers
(from the task's *.log / commands.log), every artefact with its size and hash
except multi-GB caches, and the caveats that belong to that task.  Big caches are
reported by path and shape only, because the plan keeps large files local.

Run after all tasks have produced their outputs:
    python make_manifests.py --root paper_out/20261210
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SKIP_SUFFIX = {".npy", ".pt"}
TASK_TEXT = {
    "A1": {
        "title": "原始目标与 SFP 估流严格对照",
        "goal": "Show whether the alignment flow should be estimated from the 24k "
                "single-frame prior (shipped) rather than from the raw received frame.",
        "protocol": "L=10, 27 REDS test scenes, 2430 No-Key targets/rate; six "
                    "neighbours (t+-1..3) + previous/next Key; Farneback at "
                    "flow-scale 0.5, same remap as build_analog_warped_cache.py; "
                    "four variants: none / raw target / SFP target / GT target (oracle).",
        "caveats": [
            "GT-target flow is an oracle and cannot be deployed.",
            "The reference PSNR is measured against the clean target, so a neighbour "
            "at another time cannot match it even with a perfect flow.",
            "The PRAF swap is a fixed-weight out-of-distribution intervention; the "
            "model was trained on the shipped SFP-flow cache.",
        ],
    },
    "A2": {
        "title": "五档主实验：配对增益、质量分布、定性样本",
        "goal": "Main comparison at L=5 with fixed weights: Raw / SFP-12k / SFP-24k / "
                "gated fusion / PRAF / two-seed ensemble.",
        "protocol": "L=5, 27 test scenes, 2160 No-Key frames/rate (10,800 total); "
                    "paired by (scene, frame, rate); scene-cluster bootstrap 5,000x, seed 20261210.",
        "caveats": [
            "The gated-fusion and ensemble numbers are aggregates only: the gated v3 "
            "weights were deleted in the 2026-12-06 cleanup and the ensemble script "
            "does not write per-frame dumps, so no paired test is possible for them.",
            "Q25 in the plan is reported here both as the 25th PSNR percentile and as "
            "the >=25 dB pass rate; the definitions are stated in summary.json.",
        ],
    },
    "A3": {
        "title": "参考间隔公共目标帧对照",
        "goal": "Remove the evaluation-set confound: compare L=5/10/20 only on frames "
                "that are No-Key under all three intervals (frame % 5 != 0).",
        "protocol": "REDS: PRAF dumps at L=5/10/20, 2160 common frames/rate. Xiph: "
                    "per-fold dumps of the L20/L10/L5-trained models on common frames; "
                    "cells that were never run stay empty.",
        "caveats": [
            "Xiph cells L10@L20, L5@L20 and L5@L10 do not exist and were not faked.",
            "Fold-wise spread is not a confidence interval; per-scene paired "
            "differences are reported instead.",
        ],
    },
    "A4": {
        "title": "六类参考退化组合图",
        "goal": "Redraw the Key-degradation sensitivity as six families (noise, "
                "quantisation, block loss, occlusion, shift, rotation).",
        "protocol": "Reads the fixed-seed sweeps runs/key_robustness_gop{5,10}_{base,deg}.json; "
                    "400 frames/rate; loss = each model's own clean-Key PSNR minus the "
                    "degraded PSNR; 22 conditions verified present in all four runs.",
        "caveats": [
            "Because the loss is referenced to each model's own clean PSNR, the DA-base "
            "deltas differ from the absolute-PSNR deltas printed in "
            "docs/ANALOG_ADAPTATION.md 6.22 (e.g. noise 30 dB, GOP 5: +1.85 dB here vs "
            "+1.56 dB in the doc). Both are correct under their own definition.",
            "Perturbing an independent key slot does not damage every GT-derived "
            "reference slot, as the plan notes.",
        ],
    },
    "A5": {
        "title": "Xiph 逐序列分布与运动分层",
        "goal": "Per-scene gain, Key-density benefit and a motion stratification for "
                "the 32 Xiph scenes.",
        "protocol": "Reuses runs/xiph_cv_paired.json and runs/xiph_cv_density_paired.json; "
                    "adds a GT temporal-difference motion proxy sampled every 3 frames "
                    "from data/xiph_cache/clean.npy; Spearman rank correlation over 32 scenes.",
        "caveats": [
            "Correlation is not causation: motion is confounded with texture and with "
            "the acquisition quality of each scene.",
        ],
    },
    "A6": {
        "title": "严格无数字参考的固定权重消融",
        "goal": "Measure the model when no GT-derived pixel is available: every "
                "reference slot becomes the SFP of the received frame at that time.",
        "protocol": "L=5, 27 test scenes; all 8 slots = restored[ref_frame], warped by "
                    "Farneback from the raw target; fixed PRAF weights.",
        "caveats": [
            "This is an out-of-distribution ablation with fixed weights, not a retrained "
            "pure-analog baseline.",
            "evaluate_analog.py --ref-mode keys-off only replaces the independent Key "
            "slots; this task exists because the neighbour slots that land on a Key "
            "position still carried GT pixels.",
            "figures/analog_only.png places the ablation next to Raw / SFP / hybrid.",
        ],
    },
    "A7": {
        "title": "模型复杂度与耗时",
        "goal": "Parameters, batch-1 latency and peak VRAM for SFP and PRAF, plus the "
                "offline Farneback cost.",
        "protocol": "Same GPU, 320x240, batch 1, fp16 autocast, warm-up then 30 timed "
                    "iterations; Farneback on CPU with the shipped parameters.",
        "caveats": [
            "The compute time is not a radio delivery latency.",
            "The two-seed ensemble is four PRAF forward passes, not a wider network.",
        ],
    },
    "A8": {
        "title": "统一参考派生槽退化（可选）",
        "goal": "Degrade the reference *sources* (clean Key, restored neighbour) with one "
                "fixed-seed perturbation, re-align, and measure the fixed-weight PRAF.",
        "protocol": "L=5, 27 test scenes; conditions 30 dB noise / 20 dB noise / 30% 8x8 "
                    "block loss; one CRC32-seeded draw per (condition, rate, scene, frame, "
                    "slot); Farneback from the SFP target after degradation, as shipped.",
        "caveats": [
            "This is the source-side counterpart of A4's slot-side sweep, not a real "
            "digital bit-error model.",
            "Fixed-weight out-of-distribution ablation, like A6; not a retrained robust "
            "baseline.",
        ],
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="paper_out/20261210")
    parser.add_argument("--checkpoints", nargs="*", default=[
        "runs/analog_burstk6_base64_48k_ssim_v1/best_ema.pt",
        "runs/analog_nafnet_v1/best.pt",
        "runs/analog_nafnet_24k_fft_v1/best.pt",
    ])
    args = parser.parse_args()
    root = Path(args.root)
    commit = git_commit()
    environment = {
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": commit,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": None,
        "gpu": None,
    }
    try:
        import torch

        environment["torch"] = torch.__version__
        environment["gpu"] = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        )
    except Exception:
        pass
    checkpoint_hashes = {
        path: sha256(Path(path)) for path in args.checkpoints if Path(path).exists()
    }

    for task, text in TASK_TEXT.items():
        directory = root / task
        if not directory.exists():
            print(f"skip {task}: no directory")
            continue
        artifacts = []
        for path in sorted(directory.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix in SKIP_SUFFIX:
                artifacts.append({"path": str(path.relative_to(directory)),
                                  "bytes": path.stat().st_size,
                                  "hash": "skipped (binary array/checkpoint)",
                                  "storage": "large file, kept locally"})
                continue
            artifacts.append({
                "path": str(path.relative_to(directory)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            })
        commands = {}
        for log in directory.rglob("*.log"):
            commands[log.name] = [
                line.strip() for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
                if line.strip().startswith(("python ", "praf_", "prior", "A3", "A6"))
                or " : python " in line
            ][:40]
        manifest = {
            "task": task,
            "title": text["title"],
            "goal": text["goal"],
            "protocol": text["protocol"],
            "caveats": text["caveats"],
            "environment": environment,
            "inputs": {
                "checkpoints_sha256": checkpoint_hashes,
                "data_roots": [
                    "data/analog_cache", "data/analog_restored", "data/analog_warped",
                    "data/xiph_cache",
                ],
            },
            "commands": commands,
            "artifacts": artifacts,
        }
        (directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        readme = [
            f"# {task}: {text['title']}",
            "",
            f"**目标**：{text['goal']}",
            "",
            f"**协议**：{text['protocol']}",
            "",
            "## 产物",
            "",
        ]
        for artifact in artifacts:
            if artifact["path"].endswith((".png", ".pdf", ".csv", ".json", ".jsonl")):
                readme.append(f"- `{artifact['path']}`")
        readme += ["", "## 边界与注意事项", ""]
        readme += [f"- {item}" for item in text["caveats"]]
        readme += [
            "",
            f"环境：{environment['commit']} / torch {environment['torch']} / "
            f"{environment['gpu']} / {environment['date_utc']}",
            "",
            "完整命令、校验和与文件清单见 `manifest.json`。",
        ]
        (directory / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
        print(f"wrote {directory}/manifest.json and README.md")


if __name__ == "__main__":
    main()
