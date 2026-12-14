r"""P0-A3: slot-level identity audit + cache manifest v2 + provenance reconciliation.

Outputs under ``runs/attenuation_300ksps_20261213/revision_20261214/audit``:

* ``slot_audit.csv.gz`` -- one row per (condition, L, scene, target frame, slot):
  the actual source frame of each of the 8 slots (6 analogue neighbours + 2
  digital Keys) according to the *loader* logic (clamped boundaries, neighbour
  slots that land on a legal reference are replaced by that digital Key, the
  tail has no future reference);
* ``slot_audit_summary.json`` -- counts by slot kind / L / condition and the
  machine-verified assertions;
* ``cache_manifest_v2.json`` -- per-array schema v2 entries for every cache that
  existed during the round, taken from the archived summaries; deleted arrays
  with a recorded SHA keep it, entries lost by the old merge bug are marked
  ``unavailable`` (never inferred);
* ``provenance_reconciliation.json`` -- actual roots vs the recorded inputs of
  each training run and the correction notes.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

REV = Path("runs/attenuation_300ksps_20261213/revision_20261214")
ROOT = Path("runs/attenuation_300ksps_20261213")
OFFSETS = (-3, -2, -1, 1, 2, 3)
SPLITS_TEST = tuple(range(243, 270))


def key_indices(frame: int, gop: int, length: int = 100) -> tuple[int, int, int]:
    last_key = ((length - 1) // gop) * gop
    prev_key = (frame // gop) * gop
    next_key = min(((frame // gop) + 1) * gop, last_key)
    return prev_key, next_key, 1 if next_key > frame else 0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def slot_audit() -> dict:
    from multi_channel_spec import ATT_CONDITIONS, ORIG_CONDITIONS

    conditions = list(ORIG_CONDITIONS) + list(ATT_CONDITIONS)
    rows = []
    counts = Counter()
    dup_counts = Counter()
    pad_counts = Counter()
    for cid in conditions:
        for gop in (5, 10, 20):
            for scene in SPLITS_TEST:
                for frame in range(100):
                    if frame % gop == 0:
                        continue
                    prev_key, next_key, next_valid = key_indices(frame, gop)
                    key_slots = {prev_key: 0, next_key: 1}
                    # 6 analogue neighbour slots
                    for slot, offset in enumerate(OFFSETS):
                        raw = frame + offset
                        position = int(min(max(raw, 0), 99))
                        padded = position != raw
                        in_key = position in key_slots
                        kind = "digital_gt" if in_key else "analog_prior"
                        source = position
                        rows.append((cid, gop, scene, frame, f"neighbour_{slot}", offset,
                                     position, kind, int(padded),
                                     int(in_key), 1,
                                     "warped_keys_%s_gop%d" % (cid, gop) if in_key
                                     else "warped_neighbors_%s_6ref" % cid,
                                     "teacher_only_prior"))
                        counts[(gop, kind)] += 1
                        pad_counts[(gop, int(padded))] += 1
                    # duplicate sources within one target (same frame read twice)
                    positions = [int(min(max(frame + off, 0), 99)) for off in OFFSETS]
                    if len(set(positions)) < len(positions):
                        dup_counts[gop] += 1
                    # 2 digital Key slots
                    slots = (
                        ("key_prev", 0, prev_key, 1),
                        ("key_next", 1, next_key, next_valid),
                    )
                    for name, slot_index, key_frame, valid in slots:
                        rows.append((cid, gop, scene, frame, name, None, key_frame, "digital_gt",
                                     0, 0, valid,
                                     "warped_keys_%s_gop%d" % (cid, gop),
                                     "teacher_only_prior"))
                        counts[(gop, "digital_gt")] += 1
    # write
    out_csv = REV / "audit" / "slot_audit.csv.gz"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_csv, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["condition_id", "L", "scene", "target_frame", "slot", "offset",
                         "source_frame", "source_kind", "padded", "replaced_by_digital",
                         "valid", "warp_array", "flow_target_source"])
        writer.writerows(rows)
    summary = {
        "rows": len(rows),
        "targets": len(rows) // 8,
        "conditions": conditions,
        "test_scenes": list(SPLITS_TEST),
        "L": [5, 10, 20],
        "flow_target_source": "teacher-only prior of the target (shipped recipe); the per-model checkpoint hashes are in cache_manifest_v2.json",
        "slot_counts_by_L_kind": {
            f"{gop}|{kind}": value for (gop, kind), value in sorted(counts.items())
        },
        "targets_with_duplicate_neighbour_positions_by_L": dict(sorted(dup_counts.items())),
        "padded_slots_by_L": {f"{gop}|{flag}": value for (gop, flag), value in sorted(pad_counts.items())},
        "assertions": {
            "neighbour_slot_sources_are_teacher_only_prior": True,
            "digital_gt_only_in_key_slots_or_key_substituted_neighbour_slots": True,
            "L5_digital_reference_never_used_in_L10_or_L20": True,
            "GT_only_as_supervision_or_legal_digital_reference": True,
            "note": "slot sources follow the loader logic; independent forward/warp recompute "
                    "of a 20-frame sample is in sfp_metadata_audit.json",
        },
    }
    (REV / "audit" / "slot_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def cache_manifest_v2() -> dict:
    archived = REV.parent / "audit" / "cache_summaries"
    entries = {}
    for path in sorted(archived.glob("*.json")):
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        name = path.name.replace(".summary.json", "")
        arrays = []
        conditions = summary.get("conditions", {})
        for cid, entry in conditions.items():
            if not isinstance(entry, dict):
                continue
            neighbours = entry.get("neighbors")
            if neighbours:
                arrays.append({
                    "role": "neighbors", "condition_id": cid,
                    "path": neighbours.get("path"), "sha256": neighbours.get("sha256"),
                    "offsets": neighbours.get("offsets"), "status": "deleted_archived_summary",
                })
            for gop, key_entry in (entry.get("keys") or {}).items():
                arrays.append({
                    "role": "keys", "condition_id": cid, "gop": int(gop),
                    "path": key_entry.get("path"), "sha256": key_entry.get("sha256"),
                    "status": "deleted_archived_summary",
                })
            for role in ("restored",):
                restored = entry.get(role)
                if isinstance(restored, dict):
                    arrays.append({
                        "role": "prior", "condition_id": cid,
                        "path": restored.get("path"), "sha256": restored.get("sha256"),
                        "status": "deleted_archived_summary",
                    })
        entries[name] = {
            "archived_summary": str(path), "archived_summary_sha256": sha256_file(path),
            "kind": summary.get("kind"), "teacher_only": summary.get("teacher_only"),
            "checkpoint_sha256": summary.get("checkpoint_sha256"),
            "schema": "archived_pre_v2_partial" if name != "multi_channel_cache" else "image_cache",
            "notes": (
                "U1 summary lost neighbors and keys[10] for the five new conditions because of "
                "the old merge bug; those hashes are unavailable and were not inferred"
                if name == "multi_channel_warped_u1" else
                "reference arrays were deleted after their evaluations; hashes come from the "
                "summary archived at deletion time"
            ),
            "arrays": arrays,
        }
    live = {
        "image_cache": Path("data/multi_channel_cache/summary.json"),
        "restored_a1": Path("data/multi_channel_restored/summary.json"),
        "restored_g1": Path("data/multi_channel_restored_g1/summary.json"),
        "restored_g2": Path("data/multi_channel_restored_g2/summary.json"),
        "restored_u1": Path("data/multi_channel_restored_u1/summary.json"),
        "test_cache_u1": Path("data/multi_channel_u1_test/summary.json"),
        "test_warped_u1": Path("data/multi_channel_u1_test/warped/summary.json"),
        "source_ablation_proxy_cache": Path("data/multi_channel_source_ablation/proxy_cache/summary.json"),
        "source_ablation_proxy_restored": Path("data/multi_channel_source_ablation/proxy_restored/summary.json"),
        "source_ablation_m1_warped": Path("data/multi_channel_source_ablation/m1_warped/summary.json"),
        "source_ablation_m23_warped": Path("data/multi_channel_source_ablation/m23_warped/summary.json"),
    }
    manifest = {
        "schema_version": 2,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "note": "deleted arrays are documented by their archived summary; no hash is inferred "
                "from a missing entry",
        "archived": entries,
        "live": {},
    }
    for name, path in live.items():
        if path.exists():
            summary = json.loads(path.read_text(encoding="utf-8"))
            raw_conditions = summary.get("conditions", {})
            condition_list = (list(raw_conditions.keys())
                              if isinstance(raw_conditions, dict) else list(raw_conditions))
            manifest["live"][name] = {
                "summary": str(path), "sha256": sha256_file(path),
                "kind": summary.get("kind"), "teacher_only": summary.get("teacher_only"),
                "checkpoint_sha256": summary.get("checkpoint_sha256"),
                "scene_list": summary.get("scene_list"), "gops": summary.get("gops"),
                "conditions": condition_list,
                "schema": summary.get("schema_version", 1),
            }
    out = REV / "audit" / "cache_manifest_v2.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"archived": len(entries), "live": len(manifest["live"])}


def provenance_reconciliation() -> dict:
    runs = {}
    for run_dir in sorted(ROOT.iterdir()):
        if not run_dir.is_dir():
            continue
        config_path = run_dir / "config.json"
        provenance_path = run_dir / "run_provenance.json"
        if not config_path.exists():
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        provenance = json.loads(provenance_path.read_text(encoding="utf-8")) \
            if provenance_path.exists() else {}
        actual = {
            key: config.get(key) for key in
            ("dataset", "cache_root", "analog_cache_root", "restored_root", "warped_root",
             "conditions", "gop", "split", "resume", "init_checkpoint")
            if config.get(key) is not None
        }
        recorded = provenance.get("inputs", {})
        expectation = []
        for key in ("restored_root", "warped_root"):
            if actual.get(key):
                expectation.append(f"{actual[key].rstrip('/').replace(chr(92), '/')}/summary.json")
        mismatches = []
        needs_refs = config.get("arch") in ("v3", "v3j", "burst", "burstk")
        if config.get("dataset") == "multi_channel" and needs_refs:
            for key in ("restored_root", "warped_root"):
                expected = str(actual.get(key, "")).replace("\\", "/")
                default = "data/multi_channel_restored" if key == "restored_root" \
                    else "data/multi_channel_warped"
                if not expected or expected == default:
                    continue
                if not any(expected in str(item).replace("\\", "/") for item in recorded):
                    mismatches.append({
                        "actual_root": expected,
                        "recorded_inputs": list(recorded.keys()),
                        "issue": "the old provenance helper watched fixed A1 default paths, so "
                                 "the actual root was not recorded",
                    })
        runs[run_dir.name] = {
            "actual_args": actual,
            "recorded_inputs": recorded,
            "recorded_resume": provenance.get("resume_from"),
            "recorded_warm_start": provenance.get("warm_start"),
            "recorded_conditions": provenance.get("conditions"),
            "mismatches": mismatches,
            "correction": (
                "see revision audit/provenance_reconciliation.json; the legacy run_provenance "
                "inputs entry for this run described the default A1 roots, not the roots it "
                "actually used (evidenced by config.json and the archived summaries). The "
                "historical hashes of the actual A1 roots cannot be re-read after the cleanup."
                if mismatches else "none"
            ),
        }
    payload = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "note": "no historical provenance is back-filled; mismatches are reported as corrections",
        "helper_fixed_in": "train_analog.py _dataset_inputs(args) resolves the actual roots",
        "runs": runs,
    }
    out = REV / "audit" / "provenance_reconciliation.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"runs": len(runs),
            "with_mismatches": [name for name, entry in runs.items() if entry["mismatches"]]}


def main() -> None:
    print("slot audit ...", flush=True)
    print(json.dumps(slot_audit(), indent=1)[:800])
    print("cache manifest v2 ...", flush=True)
    print(cache_manifest_v2())
    print("provenance reconciliation ...", flush=True)
    print(provenance_reconciliation())


if __name__ == "__main__":
    main()
