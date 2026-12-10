r"""Write the final-round manifest: environment, commands, artefact hashes, checks.

Run after the stats and figure scripts:
    python runs/paper_figures_final_20261210/scripts/make_manifest.py
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("runs/paper_figures_final_20261210")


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
    environment = {
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": commit,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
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
        artifacts.append({
            "path": str(path.relative_to(ROOT)),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        })

    manifest = {
        "round": "final-20261210",
        "scope": "figure standardisation and final statistical corrections only; "
                 "no retraining, no weight changes, no wireless",
        "requirements": [
            "docs/PAPER_FIGURE_FINAL_POLISH_20261210.md",
            "docs/PAPER_FIGURE_PRESENTATION_STANDARD.md",
        ],
        "environment": environment,
        "inputs": {
            "round1": "runs/paper_figures_20261210/",
            "round2": "runs/paper_figures_revision_20261210/",
            "frozen_tables": ["runs/paper_figures_20261210/A2/data.csv"],
            "checkpoint_sha256": {
                "sfp": "recorded in data/a6_evidence.json",
                "praf": "recorded in data/a6_evidence.json",
            },
        },
        "corrections": {
            "A2": "pure PSNR>=25 percentages were mislabelled as the joint Q25; both are "
                  "reported separately in data/a2_gates.csv",
            "A3": "own_set vs common_set separated; fold membership asserted per row; "
                  "fold-equal is the primary Xiph weighting",
            "A5": "frame/sequence/fold equal means recomputed per definition",
            "A6": "slot denominators use 86,400 total; evidence archived with hashes and "
                  "a Digital-Reference-time re-audit",
            "A8": "deg-flow minus clean-flow bootstrapped per frame, 27 scenes, 5000 draws",
            "A7": "invalid online timing removed; end-to-end re-measurement deferred",
        },
        "artifacts": artifacts,
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    print(f"wrote {ROOT}/manifest.json with {len(artifacts)} artefacts")


if __name__ == "__main__":
    main()
