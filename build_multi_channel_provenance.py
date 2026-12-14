r"""Assemble the top-level manifest and the cache provenance record (§7).

Writes into ``runs/attenuation_300ksps_20261213``:

* ``manifest.json`` -- source commits, dataset hashes, the actual conditions,
  splits, counts and the payload definition;
* ``audit/cache_provenance.json`` -- coverage, checkpoint hashes, every L/slot
  source, and the reproducibility checks of every cache actually used.

Everything is read from the artifacts already on disk (audit JSON, cache
summaries, run configs); nothing is recomputed.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

ROOT = Path("runs/attenuation_300ksps_20261213")
DATA = Path("data")


def sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(path: Path = Path(".")) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main() -> None:
    audit = read_json(ROOT / "audit" / "dataset_audit.json")
    cache = read_json(DATA / "multi_channel_cache" / "summary.json")
    restored = read_json(DATA / "multi_channel_restored" / "summary.json")
    restored_u1 = read_json(DATA / "multi_channel_restored_u1" / "summary.json")
    warped = read_json(DATA / "multi_channel_warped" / "summary.json")
    restored_g1 = read_json(DATA / "multi_channel_restored_g1" / "summary.json")
    restored_g2 = read_json(DATA / "multi_channel_restored_g2" / "summary.json")
    warped_g1 = read_json(DATA / "multi_channel_warped_g1" / "summary.json")
    warped_g2 = read_json(DATA / "multi_channel_warped_g2" / "summary.json")

    runs = {}
    for run_dir in sorted(path for path in ROOT.iterdir() if path.is_dir()):
        config_path = run_dir / "config.json"
        if not config_path.exists():
            continue
        config = read_json(config_path)
        checkpoints = {}
        for checkpoint in sorted(run_dir.glob("best*.pt")) + sorted(run_dir.glob("last.pt")):
            checkpoints[checkpoint.name] = {
                "sha256": sha256(checkpoint),
                "bytes": checkpoint.stat().st_size,
            }
        runs[run_dir.name] = {
            "config": config,
            "config_sha256": sha256(config_path),
            "provenance": read_json(run_dir / "run_provenance.json"),
            "checkpoints": checkpoints,
        }

    manifest = {
        "task": "docs/ATTENUATION_300KSPS_TRAINING_TEST_PLAN_20261213.md",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_commits": {
            "this_repo": git_commit(Path(".")),
            "receive_analysis_repo": "hybrid_receive@58a2025f2412ab2204bc31b920502340f212da26",
        },
        "data_roots": audit.get("data_roots"),
        "dataset": {
            "manifest": audit.get("manifest"),
            "audit": {
                "path": str(ROOT / "audit" / "dataset_audit.json"),
                "sha256": sha256(ROOT / "audit" / "dataset_audit.json"),
                "status": audit.get("status"),
            },
            "file_hash_dump": audit.get("hashes"),
            "retransmission_source_list": audit.get("retransmission", {}),
        },
        "conditions": {
            cid: {
                "capture_id": entry["capture_id"],
                "family": entry["family"],
                "pixel_rate_ksps": entry["pixel_rate_ksps"],
                "attenuation_db": entry["attenuation_db"],
                "records": entry["bmp"],
                "retransmitted_frames": entry["retransmitted_frames"],
            }
            for cid, entry in audit.get("per_condition", {}).items()
        },
        "splits": {name: {"scenes": value["count"], "first": value["scenes"][0],
                          "last": value["scenes"][-1]}
                   for name, value in audit.get("splits", {}).items()},
        "counts": {
            "manifest_rows": audit.get("manifest_rows"),
            "split_counts": audit.get("split_counts"),
            "raw_psnr_per_frame_mean": {
                cid: value.get("measured_per_frame_psnr")
                for cid, value in audit.get("raw_psnr_cross_check", {}).items()
            },
        },
        "payload_definition": "uncompressed 8-bit grayscale: 320*240*8 bit = 75 KiB per digital frame",
        "runs": runs,
        "caches": {
            "images": str(DATA / "multi_channel_cache" / "summary.json"),
            "restored_a1": str(DATA / "multi_channel_restored" / "summary.json"),
            "restored_u1": str(DATA / "multi_channel_restored_u1" / "summary.json"),
            "warped_a1": str(DATA / "multi_channel_warped" / "summary.json"),
            "warped_u1": str(DATA / "multi_channel_warped_u1" / "summary.json"),
        },
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                        encoding="utf-8")

    def cache_entry(summary: dict, root: Path) -> dict:
        conditions = summary.get("conditions", {})
        arrays = []
        for cid, entry in conditions.items():
            if isinstance(entry, dict):
                arrays.append({"condition_id": cid, "path": entry.get("path"),
                               "sha256": entry.get("sha256"),
                               "coverage": entry.get("coverage"),
                               "verify": entry.get("verify")})
        return {
            "summary": {"path": str(root / "summary.json"), "sha256": sha256(root / "summary.json")},
            "kind": summary.get("kind"),
            "teacher_only": summary.get("teacher_only"),
            "checkpoint_sha256": summary.get("checkpoint_sha256"),
            "shape": summary.get("shape"),
            "conditions": arrays,
        }

    def warped_entry(summary: dict, root: Path) -> dict:
        conditions = {}
        for cid, entry in summary.get("conditions", {}).items():
            neighbours = entry.get("neighbors") or {}
            keys = {
                gop: {"path": value.get("path"), "sha256": value.get("sha256")}
                for gop, value in (entry.get("keys") or {}).items()
            }
            conditions[cid] = {
                "neighbours": {"path": neighbours.get("path"), "sha256": neighbours.get("sha256"),
                               "offsets": neighbours.get("offsets")},
                "keys": keys,
            }
        return {
            "summary": {"path": str(root / "summary.json"), "sha256": sha256(root / "summary.json")},
            "flow": summary.get("flow"),
            "offsets": summary.get("offsets"),
            "gops": summary.get("gops"),
            "teacher_cache": summary.get("teacher_cache"),
            "conditions": conditions,
        }

    provenance = {
        "task": "docs/ATTENUATION_300KSPS_TRAINING_TEST_PLAN_20261213.md §4.2 / §7",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "rules": {
            "prior": "teacher-only: every frame including Key positions stores the SFP output; "
                     "no GT is ever written into the prior",
            "neighbours": "six analogue neighbours t-3..t+3 warped by offline Farneback flow "
                          "estimated from the teacher-only restored target",
            "key_slots": "one cache per L, built from the clean GT at that L's own prev/next Key "
                         "positions with the same flow estimator; an L=5 reference can never "
                         "enter an L=10 target or neighbour slot",
            "loader_substitution": "a neighbour slot whose frame position is a Key of the current "
                                   "L is replaced by that Key's aligned digital slot at load time "
                                   "(recorded per frame as neighbour_key_substituted)",
            "metadata": "the SFP metadata vector is frozen at its training gop=10, so the prior is "
                        "independent of the evaluation L (audited in the run provenance)",
        },
        "images": {
            "summary": {"path": str(DATA / "multi_channel_cache" / "summary.json"),
                        "sha256": sha256(DATA / "multi_channel_cache" / "summary.json")},
            "manifest_sha256_at_build": cache.get("manifest", {}).get("sha256"),
            "audit_sha256_at_build": cache.get("audit", {}).get("sha256"),
            "arrays": {
                name: {"path": value.get("path"), "sha256": value.get("sha256"),
                       "bytes": value.get("bytes"), "reused": value.get("reused")}
                for name, value in cache.get("arrays", {}).items()
            },
        },
        "restored_a1": cache_entry(restored, DATA / "multi_channel_restored"),
        "restored_u1": cache_entry(restored_u1, DATA / "multi_channel_restored_u1"),
        "restored_g1": cache_entry(restored_g1, DATA / "multi_channel_restored_g1"),
        "restored_g2": cache_entry(restored_g2, DATA / "multi_channel_restored_g2"),
        "warped_g1": warped_entry(warped_g1, DATA / "multi_channel_warped_g1"),
        "warped_g2": warped_entry(warped_g2, DATA / "multi_channel_warped_g2"),
        "archived_summaries": {
            path.name: {"path": str(path), "sha256": sha256(path)}
            for path in sorted((ROOT / "audit" / "cache_summaries").glob("*.json"))
        },
        "deleted_caches": {
            "record": str(ROOT / "audit" / "deleted_caches_u1.json"),
            "sha256": sha256(ROOT / "audit" / "deleted_caches_u1.json"),
            "note": "the A1/R0 reference arrays were removed to make room for the ten-condition "
                    "U1 caches; their summaries (incl. every array SHA-256) are archived above "
                    "and each rebuild command is in the deletion record",
        },
        "reproducibility": {
            "teacher_verification": "each condition re-infers 20 sampled frames one at a time; "
                                    "max |diff| = 1 LSB and zero frames above 1 LSB (batch rounding)",
            "independent_recompute": "see data/multi_channel_restored*/summary.json "
                                     "conditions[*].verify",
            "cache_hashes": "every array SHA-256 is recorded in the summaries above (live or "
                            "archived); the cache arrays themselves are not committed to Git",
        },
    }
    (ROOT / "audit" / "cache_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({
        "manifest": str(ROOT / "manifest.json"),
        "cache_provenance": str(ROOT / "audit" / "cache_provenance.json"),
        "runs": sorted(runs),
        "restored_conditions": len(restored.get("conditions", {})),
        "warped_conditions": len(warped.get("conditions", {})),
    }, indent=2))


if __name__ == "__main__":
    main()


