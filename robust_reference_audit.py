r"""Protocol audits: visible-input mask, per-slot origins, runtime/look-ahead."""

from __future__ import annotations

import csv
import gzip
import json
import os
import platform
from pathlib import Path

from robust_reference_build import sha256_file, write_json
from robust_reference_spec import (
    CONDITIONS,
    DATA,
    EXPECTED_PRAF_SHA,
    EXPECTED_SFP_SHA,
    FRAMES,
    OFFSETS,
    PRAF_CHECKPOINT,
    RUN,
    SCENES,
    SFP_CHECKPOINT,
    TEST_CONFIGS,
    config_name,
    condition_of,
    digital_path,
    key_indices,
    keys_path,
    median_ref_path,
    neighbors_path,
    praf_pred_path,
    prior_path,
    restored_ref_path,
    selected_digital_path,
    sfp_eval_path,
    temporal_ref_path,
)


def write_mask_audit() -> None:
    path = RUN / "audit" / "availability_mask.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "cfg", "L", "scene", "frame", "visible_side", "analog_raw_allowed",
            "sfp_prior_allowed", "digital_allowed", "receiver_json_allowed", "gt_allowed_for_online",
            "boundary_clamped", "next_key_valid"])
        writer.writeheader()
        for key, gop in TEST_CONFIGS:
            for scene in SCENES["test"]:
                for frame in range(FRAMES):
                    k = frame % gop == 0
                    _, _, nv = key_indices(frame, gop)
                    writer.writerow({
                        "cfg": config_name(key, gop), "L": gop, "scene": f"{scene:03d}", "frame": frame,
                        "visible_side": "K_digital" if k else "A_analog",
                        "analog_raw_allowed": int(not k), "sfp_prior_allowed": int(not k),
                        "digital_allowed": int(k), "receiver_json_allowed": int(k),
                        "gt_allowed_for_online": 0, "boundary_clamped": int(frame < 3 or frame >= 97),
                        "next_key_valid": nv,
                    })
    print("wrote availability mask", path, flush=True)


def write_slot_audit() -> None:
    path = RUN / "audit" / "slot_audit.csv.gz"
    prior_summary = json.loads(prior_path("test").with_suffix(".json").read_text())
    base_summary = json.loads(neighbors_path("test").with_suffix(".json").read_text())
    fields = ["cfg", "L", "key", "variant", "used_by_arms", "scene", "target_frame", "slot_kind",
              "slot_index", "offset", "source_frame", "source_kind", "source_array_sha256",
              "warp_output_sha256", "flow_target_frame", "flow_target_kind", "flow_method",
              "flow_scale", "clamped", "replaced_by_key_cache", "key_index", "next_key_valid",
              "duplicate_source", "lookahead_frames", "available", "component_flow_cache"]
    use = {"D": "H0,H1,H2,F0,F1,F2,F3,F_oracle; PRAF(D) keys",
           "D1": "H6,B3 pure-digital; D1 reference",
           "R": "H3,H4,H5; restored-reference keys",
           "B4": "H7; fair adaptive D-select digital reference"}
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key, gop in TEST_CONFIGS:
            for variant in ("D", "D1", "R", "B4"):
                ks = json.loads(keys_path("test", key, gop, variant).with_suffix(".json").read_text())
                if variant == "D":
                    source_sha = sha256_file(digital_path("test", key))
                elif variant == "D1":
                    source_sha = sha256_file(median_ref_path("test", key))
                else:
                    source_sha = sha256_file(restored_ref_path("test", key, gop))
                if variant == "B4":
                    source_sha = sha256_file(selected_digital_path("test", key))
                for local, scene in enumerate(SCENES["test"]):
                    for target in range(FRAMES):
                        if target % gop == 0:
                            continue  # PRAF never runs on K-time analog modalities
                        pk, nk, nv = key_indices(target, gop)
                        key_slots = {pk: 0, nk: 1}
                        for si, offset in enumerate(OFFSETS):
                            position = min(max(target + offset, 0), FRAMES - 1)
                            clamped = int(position != target + offset)
                            if position % gop == 0:
                                if position not in key_slots:
                                    raise RuntimeError("unexpected K neighbour")
                                writer.writerow({
                                    "cfg": config_name(key, gop), "L": gop, "key": key, "variant": variant,
                                    "used_by_arms": use[variant], "scene": f"{scene:03d}",
                                    "target_frame": target, "slot_kind": "neighbor_at_K_replaced",
                                    "slot_index": si, "offset": offset, "source_frame": position,
                                    "source_kind": f"K_{variant}_digital_reference", "source_array_sha256": source_sha,
                                    "warp_output_sha256": ks["sha256"], "flow_target_frame": target,
                                    "flow_target_kind": "SFP_prior_at_A", "flow_method": "Farneback", "flow_scale": 0.5,
                                    "clamped": clamped, "replaced_by_key_cache": 1,
                                    "key_index": key_slots[position], "next_key_valid": nv,
                                    "duplicate_source": int(pk == nk), "lookahead_frames": max(0, position - target),
                                    "available": 1, "component_flow_cache": keys_path("test", key, gop, variant).name,
                                })
                            else:
                                writer.writerow({
                                    "cfg": config_name(key, gop), "L": gop, "key": key, "variant": variant,
                                    "used_by_arms": use[variant], "scene": f"{scene:03d}",
                                    "target_frame": target, "slot_kind": "neighbor_at_A", "slot_index": si,
                                    "offset": offset, "source_frame": position,
                                    "source_kind": "A_legal_sfp_prior", "source_array_sha256": prior_summary["sha256"],
                                    "warp_output_sha256": base_summary["sha256"], "flow_target_frame": target,
                                    "flow_target_kind": "SFP_prior_at_A", "flow_method": "Farneback", "flow_scale": 0.5,
                                    "clamped": clamped, "replaced_by_key_cache": 0, "key_index": "",
                                    "next_key_valid": nv, "duplicate_source": 0,
                                    "lookahead_frames": max(0, position - target), "available": 1,
                                    "component_flow_cache": neighbors_path("test").name,
                                })
                        for ki, kframe in enumerate((pk, nk)):
                            writer.writerow({
                                "cfg": config_name(key, gop), "L": gop, "key": key, "variant": variant,
                                "used_by_arms": use[variant], "scene": f"{scene:03d}",
                                "target_frame": target, "slot_kind": "key_reference", "slot_index": 6 + ki,
                                "offset": kframe - target, "source_frame": kframe,
                                "source_kind": f"K_{variant}_digital_reference", "source_array_sha256": source_sha,
                                "warp_output_sha256": ks["sha256"], "flow_target_frame": target,
                                "flow_target_kind": "SFP_prior_at_A", "flow_method": "Farneback", "flow_scale": 0.5,
                                "clamped": 0, "replaced_by_key_cache": 0, "key_index": ki,
                                "next_key_valid": nv, "duplicate_source": int(pk == nk),
                                "lookahead_frames": max(0, kframe - target), "available": 1,
                                "component_flow_cache": keys_path("test", key, gop, variant).name,
                            })
                    if (local + 1) % 9 == 0:
                        print(f"  slot audit {config_name(key,gop)} {variant} {local+1}/27", flush=True)
    print("wrote slot audit", path, flush=True)


def write_runtime() -> None:
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        props = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
        vram = round(props.total_memory / 1024 ** 3, 2) if props else None
    except Exception:  # noqa: BLE001
        gpu, vram = "unknown", None
    env = {"gpu": gpu, "vram_gib": vram, "cpu": platform.processor(), "platform": platform.platform(),
           "python": platform.python_version(), "torch": getattr(__import__("torch"), "__version__", "unknown")}
    rows = []
    for split in ("val", "test"):
        s = json.loads(sfp_eval_path(split).with_suffix(".json").read_text())
        rows.append({"component": "sfp_fp32_eval", "split": split, "cfg": "", "variant": "", "frames": 2700,
                     "seconds": s["seconds"], "seconds_per_frame": s["seconds"] / 2700,
                     "lookahead_frames": 0, "wall_time_lookahead_estimate_s": 0.0,
                     "gpu": gpu, "vram_gib": vram, "precision": "FP32", "note": "causal per-frame SFP"})
    for key, gop in TEST_CONFIGS:
        cond = condition_of(key)
        digital_frame_s = 320 * 240 * 8 / cond.rate_hz
        analog_frame_s = 320 * 240 / 300_000
        tsumm = json.loads(temporal_ref_path("test", gop).with_suffix(".json").read_text())
        rsumm = json.loads(restored_ref_path("test", key, gop).with_suffix(".json").read_text())
        nsumm = json.loads(neighbors_path("test").with_suffix(".json").read_text())
        for component, seconds, nframes, note in (
            ("temporal_T_farneback_build", tsumm["seconds"], 27 * (100 // gop), "one-time offline build; nearest legal A SFP neighbours; shared across rates at same L"),
            ("restored_R_blend_build", rsumm["seconds"], 27 * (100 // gop), "one-time offline uint8 blend at K; val-selected w=1 -> R==D1"),
            ("base_A_neighbours_build", nsumm["seconds"], 27 * 95, "one-time offline six-neighbour Farneback warp cache, shared across configs"),
        ):
            rows.append({"component": component, "split": "test", "cfg": config_name(key, gop),
                         "variant": "setup", "frames": nframes, "seconds": seconds,
                         "seconds_per_frame": seconds / nframes, "lookahead_frames": 0,
                         "wall_time_lookahead_estimate_s": 0.0, "gpu": "CPU Farneback/NumPy",
                         "vram_gib": vram, "precision": "float32 flow -> uint8", "note": note})
        for variant in ("D", "D1", "R", "B4"):
            s = json.loads(praf_pred_path("test", key, gop, variant).with_suffix(".json").read_text())
            ksumm = json.loads(keys_path("test", key, gop, variant).with_suffix(".json").read_text())
            rows.append({"component": "keys_farneback_build", "split": "test", "cfg": config_name(key, gop),
                         "variant": variant, "frames": s["frames_nonzero_A"] * 2,
                         "seconds": ksumm["seconds"], "seconds_per_frame": ksumm["seconds"] / (s["frames_nonzero_A"] * 2),
                         "lookahead_frames": 0, "wall_time_lookahead_estimate_s": 0.0,
                         "gpu": "CPU Farneback", "vram_gib": vram, "precision": "float32 flow -> uint8",
                         "note": "one-time cache build: two key warps per legal A target; flow target is SFP prior at A"})
            rows.append({"component": "praf_frozen_inference", "split": "test", "cfg": config_name(key, gop),
                         "variant": variant, "frames": s["frames_nonzero_A"], "seconds": s["seconds"],
                         "seconds_per_frame": s["seconds"] / s["frames_nonzero_A"],
                         "lookahead_frames": gop - 1,
                         "wall_time_lookahead_estimate_s": max(3 * analog_frame_s, (gop - 1) * digital_frame_s),
                         "gpu": gpu, "vram_gib": vram, "precision": "CUDA autocast FP16 -> FP32 storage",
                         "note": "max future next-key distance L-1; future analog neighbours up to 3; bidirectional, not real-time"})
        # Gate features read T at both adjacent K references. Computing T for
        # the next K needs the legal A frame one step after that K, so the soft
        # reliability gate extends the offline look-ahead by one frame (to L).
        for gate_name in ("F3_H1_D-beta_gate", "H5_R-beta_gate"):
            rows.append({"component": "gate_feature_lookahead", "split": "test", "cfg": config_name(key, gop),
                         "variant": gate_name, "frames": s["frames_nonzero_A"] if 's' in locals() else "",
                         "seconds": "", "seconds_per_frame": "",
                         "lookahead_frames": gop,
                         "wall_time_lookahead_estimate_s": max(4 * analog_frame_s, gop * digital_frame_s),
                         "gpu": "", "vram_gib": vram, "precision": "CPU feature extraction",
                         "note": "gate uses T at next K; T(next K) uses right A neighbour (next K + 1), so max overall lookahead is L frames; offline non-causal"})
        rows.append({"component": "digital_reference_temporal_restorer", "split": "test", "cfg": config_name(key, gop),
                     "variant": "T/R", "frames": 27 * (100 // gop), "seconds": rsumm["seconds"],
                     "seconds_per_frame": rsumm["seconds"] / (27 * (100 // gop)),
                     "lookahead_frames": 1,
                     "wall_time_lookahead_estimate_s": analog_frame_s if gop > 1 else 0.0,
                     "gpu": "", "vram_gib": vram, "precision": "CPU Farneback + uint8 blend",
                     "note": "at interior K needs the next legal A analog SFP (one frame ahead); boundary k=0 keeps one-sided right hold"})
    out = RUN / "runtime.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    write_json(RUN / "audit" / "runtime_environment.json", {
        **env, "wall_time_estimates": {
            "analog_frame_seconds_300ksps": 320 * 240 / 300_000,
            **{f"digital_{r}Mbps_frame_seconds": 320 * 240 * 8 / (r * 1_000_000) for r in (1, 2, 3, 4)}},
        "note": "payload/frame-length based estimates; not measured end-to-end latency or equal-budget claim"})
    print("wrote runtime.csv", len(rows), flush=True)


def write_asset_hashes() -> None:
    weights = {}
    for name, path, expected in (("u1_sfp_raw24k", SFP_CHECKPOINT, EXPECTED_SFP_SHA),
                                 ("u1_praf_ema52k", PRAF_CHECKPOINT, EXPECTED_PRAF_SHA)):
        got = sha256_file(path)
        if got != expected:
            raise RuntimeError(f"weight hash mismatch {path}")
        weights[name] = {"path": str(path.relative_to(Path(__file__).resolve().parent)), "sha256": got}
    assets = {"weights": weights, "caches": {}, "predictions": {}, "receipts": {}}
    for path in sorted((DATA / "prior").glob("*.json")):
        assets["caches"][str(path.relative_to(DATA))] = json.loads(path.read_text())
    for path in sorted((DATA / "warped").glob("test/**/*.json")):
        assets["caches"][str(path.relative_to(DATA))] = json.loads(path.read_text())
    for path in sorted((DATA / "predictions").glob("test/**/*.json")):
        assets["predictions"][str(path.relative_to(DATA))] = json.loads(path.read_text())
    for path in sorted((DATA / "reference_restored").glob("test/**/*.json")):
        assets["caches"][str(path.relative_to(DATA))] = json.loads(path.read_text())
    for name in ("val_calibration.json", "gate_D.json", "gate_D1.json", "digital_select.json"):
        assets["receipts"][name] = json.loads((RUN / "configs" / name).read_text())
    write_json(RUN / "audit" / "asset_hashes.json", assets)
    print("wrote asset hashes", flush=True)


def write_receiver_diagnostics() -> None:
    rows = []
    numeric = ["frame_correlation", "row_sync_false_n", "predicted_rows_n", "filled_rows", "filled_pixels",
               "clock_error_ppm", "row_corr_mean", "row_corr_std", "row_corr_min", "row_half_distance_mean"]
    for path in sorted((DATA / "receiver_metadata").glob("*.csv")):
        name = path.stem
        split = name.rsplit("_", 1)[1]; cfg = name.rsplit("_", 1)[0]
        with path.open(newline="", encoding="utf-8") as handle:
            rr = list(csv.DictReader(handle))
        vals = {k: [float(r[k]) for r in rr] for k in numeric}
        rows.append({
            "cfg": cfg, "split": split, "frames": len(rr),
            "frame_correlation_mean": sum(vals["frame_correlation"]) / len(rr),
            "frame_correlation_min": min(vals["frame_correlation"]),
            "row_sync_abnormal_frames": sum(1 for r in rr if int(r["row_sync_false_n"]) > 0 or int(r["predicted_rows_n"]) > 0),
            "row_sync_false_total": int(sum(vals["row_sync_false_n"])),
            "predicted_rows_total": int(sum(vals["predicted_rows_n"])),
            "filled_rows_min": min(vals["filled_rows"]), "filled_pixels_min": min(vals["filled_pixels"]),
            "clock_error_ppm_mean": sum(vals["clock_error_ppm"]) / len(rr),
            "row_corr_mean_min": min(vals["row_corr_mean"]),
            "row_corr_mean_mean": sum(vals["row_corr_mean"]) / len(rr),
        })
    out = RUN / "receiver_diagnostics.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote receiver diagnostics", out, flush=True)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("stages", nargs="+", choices=("mask", "slot", "runtime", "hashes", "receiver"))
    a = p.parse_args()
    if "mask" in a.stages:
        write_mask_audit()
    if "slot" in a.stages:
        write_slot_audit()
    if "runtime" in a.stages:
        write_runtime()
    if "hashes" in a.stages:
        write_asset_hashes()
    if "receiver" in a.stages:
        write_receiver_diagnostics()
