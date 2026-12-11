r"""Manifest for the system-baseline round: environment, commands, artefact hashes."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("runs/system_baselines_20261211")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    environment = {"date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "commit": commit, "python": sys.version.split()[0],
                   "platform": platform.platform()}
    try:
        import torch
        environment["torch"] = torch.__version__
        environment["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        pass
    artifacts = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        artifacts.append({"path": str(path.relative_to(ROOT)),
                          "bytes": path.stat().st_size, "sha256": sha256(path)})
    manifest = {
        "round": "system-baselines-20261211",
        "requirement": "docs/SYSTEM_BASELINE_COMPARISON_20261211.md",
        "scope": "offline system comparison on the existing successful captures; GT used as the "
                 "ideal digital payload, no new capture, no retraining, no wireless",
        "environment": environment,
        "inputs": {
            "raw": "data/analog_cache/noisy_<rate>.npy",
            "sfp": "data/paper_figures_revision_20261210/teacher/teacher_<rate>.npy (teacher-only)",
            "hybrid_weights": "runs/analog_burstk6_base64_48k_ssim_v1/best_ema.pt",
            "hybrid_dumps": {
                "L5": "runs/paper_figures_20261210/A2/dumps/praf_l5.samples.jsonl",
                "L10": "runs/analog_burstk6_base64_48k_ssim_v1/test_best_ema.samples.jsonl",
                "L20": "runs/paper_figures_20261210/A3/dumps/praf_l20.samples.jsonl",
            },
            "gt": "data/analog_cache/clean.npy",
            "gt_leak_audit": "runs/paper_figures_final_20261210/data/a6_evidence.json",
        },
        "definitions": {
            "Q25": "MSE <= 10^-2.5 AND SSIM >= 0.90",
            "Q30": "MSE <= 10^-3 AND SSIM >= 0.95",
            "pooled_psnr": "10log10(1/mean MSE); null (infinite) for the lossless GT row",
            "payload": "uncompressed 8-bit grey: 75 KiB per digital frame",
            "ci": "27 scenes, scene-cluster bootstrap 5000, seed 20261211",
            "scopes": "full video (all 2700 frames/rate) and analog targets (non-reference frames of each L)",
        },
        "commands": {
            "metrics": "python runs/system_baselines_20261211/scripts/compute_full_metrics.py",
            "tables": "python runs/system_baselines_20261211/scripts/build_systems.py",
            "figures": "python runs/system_baselines_20261211/scripts/figures_system.py",
            "interp": "python runs/system_baselines_20261211/scripts/a_s4_interp.py",
        },
        "artifacts": artifacts,
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    print(f"wrote {ROOT}/manifest.json with {len(artifacts)} artefacts")


if __name__ == "__main__":
    main()
