r"""Index every checkpoint used by the attenuation report (§7).

Writes ``runs/attenuation_300ksps_20261213/checkpoints_index.csv`` with the model,
source run, SHA-256, best step, the validation metric that selected it, and
whether the saved weights are EMA or raw.  Weights stay local; only the index and
the hashes enter Git.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="runs/attenuation_300ksps_20261213")
    parser.add_argument("--out", default="runs/attenuation_300ksps_20261213/checkpoints_index.csv")
    parser.add_argument("--extra", nargs="*", default=[
        "runs/analog_nafnet_24k_fft_v1/best.pt",
        "runs/analog_burstk6_base64_48k_ssim_v1/best_ema.pt",
        "runs/analog_burstk6_base64_48k_ssim_v1/best.pt",
    ], help="historical checkpoints used as R0 fixed-weight baselines")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    candidates = sorted(run_dir.glob("*/best*.pt")) + sorted(run_dir.glob("*/last.pt"))
    candidates.extend(Path(path) for path in args.extra if Path(path).exists())
    rows = []
    for path in candidates:
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as error:  # noqa: BLE001
            rows.append({"checkpoint": str(path), "sha256": sha256(path), "error": str(error)})
            continue
        config_path = path.parent / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        rows.append({
            "checkpoint": str(path),
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
            "arch": config.get("arch") or (checkpoint.get("args") or {}).get("arch"),
            "base": config.get("base") or (checkpoint.get("args") or {}).get("base"),
            "dataset": config.get("dataset") or (checkpoint.get("args") or {}).get("dataset"),
            "conditions": ";".join(
                (checkpoint.get("train_conditions") or config.get("conditions") or "").split(",")
                if isinstance(checkpoint.get("train_conditions") or config.get("conditions"), str)
                else (checkpoint.get("train_conditions") or [])
            ),
            "gop": config.get("gop") or (checkpoint.get("args") or {}).get("gop"),
            "seed": config.get("seed") or (checkpoint.get("args") or {}).get("seed"),
            "step": checkpoint.get("step"),
            "best_val_psnr": checkpoint.get("best_val_psnr"),
            "selection_metric": checkpoint.get("selection_metric"),
            "ema": bool(checkpoint.get("ema")),
            "warm_start": (json.dumps(checkpoint.get("warm_start"), ensure_ascii=False)
                           if checkpoint.get("warm_start") else ""),
            "source_run": str(path.parent),
            "error": "",
        })
        print(f"{path}  step={checkpoint.get('step')} "
              f"best_val={checkpoint.get('best_val_psnr')} ema={bool(checkpoint.get('ema'))}")
    fieldnames = list(rows[0]) if rows else ["checkpoint"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
