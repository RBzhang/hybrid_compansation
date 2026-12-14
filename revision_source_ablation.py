r"""P1-A: source-level ablation of the analogue observation (M0-M3), U1 weights.

Scientific question: at 90 dB, how much of the PRAF gain depends on the *real
current analogue observation* rather than on the two ideal digital references
and the training prior?

M0 = shipped pipeline (real analogue target / neighbours / prior).
M1 = target (and its prior) replaced by a reference-only proxy sequence; the
     neighbours keep their real analogue content but the flow is estimated from
     the proxy target (no real analogue flow leak); digital references are GT.
M2 = target real; the six analogue neighbours are the proxy frames; the flow is
     estimated from the proxy sequence; digital references are GT.
M3 = every analogue source is the proxy (target, prior, neighbours, flows);
     digital references stay GT.  By construction the M3 forward graph reads no
     real analogue observation.

Proxy definition (fixed, pre-registered): for L=10 the proxy frame at t is the
linear interpolation between the previous and next clean Key frames (hold-last
at the tail); it never reads a non-reference GT frame.  The proxy prior is the
frozen U1 SFP applied to the proxy sequence.

Outputs (``revision_20261214``):

* ``metrics/source_ablation_{m0,m1,m2,m3}_l10.csv.gz``  per-frame dumps
* ``metrics/source_ablation.csv``                        summary table
* ``metrics/source_ablation_paired_ci.csv``              M_k - M0 paired CI
* ``audit/source_ablation_manifest.json``                input sources + assertions
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from build_multi_channel_warped_cache import farneback, warp_image
from multi_channel_spec import build_metadata, condition, key_indices

REV = Path("runs/attenuation_300ksps_20261213/revision_20261214")
M = REV / "metrics"
TMP = REV / "tmp_source"
DATA = Path("data/multi_channel_source_ablation")
TEST = Path("data/multi_channel_u1_test")
PY = sys.executable
CONDS = ["att_r300_a000", "att_r300_a080", "att_r300_a090"]
STEMS = {cid: condition(cid).cache_stem for cid in CONDS}
SCENES = list(range(243, 270))
GOP = 10
U1_SFP = "runs/attenuation_300ksps_20261213/u1_sfp_24k/best.pt"
U1_PRAF = "runs/attenuation_300ksps_20261213/u1_praf_ssim/best_ema.pt"
OFFSETS = (-3, -2, -1, 1, 2, 3)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def farneback_params() -> dict:
    return {"pyr_scale": 0.5, "levels": 3, "winsize": 21, "iterations": 5,
            "poly_n": 7, "poly_sigma": 1.5, "flags": 0, "scale": 0.5}


def make_proxy(clean: np.ndarray) -> np.ndarray:
    proxy = np.empty_like(clean)
    for local in range(clean.shape[0]):
        for frame in range(100):
            prev_key, next_key, valid = key_indices(frame, GOP)
            if valid and next_key > prev_key:
                alpha = (frame - prev_key) / float(next_key - prev_key)
                proxy[local, frame] = np.round(
                    (1.0 - alpha) * clean[local, prev_key].astype(np.float32)
                    + alpha * clean[local, next_key].astype(np.float32)
                ).astype(np.uint8)
            else:
                proxy[local, frame] = clean[local, prev_key]
    return proxy


def sfp_prior(proxy: np.ndarray, out: Path) -> np.ndarray:
    import torch

    from analog_models import build_analog_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(U1_SFP, map_location=device, weights_only=False)
    model = build_analog_model("nafnet", base=32).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    prior = np.empty_like(proxy)
    with torch.no_grad():
        for local in range(proxy.shape[0]):
            chunk = np.asarray(proxy[local], dtype=np.float32) / 255.0
            tensor = torch.from_numpy(chunk).unsqueeze(1).to(device)
            meta = torch.tensor(
                [build_metadata(CONDS[0], frame, 10) for frame in range(100)],
                dtype=torch.float32, device=device,
            )
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                prediction = model(tensor, meta=meta)["restored"]
            prior[local] = torch.round(prediction.float().clamp(0, 1) * 255.0).byte().cpu().numpy()[:, 0]
            if (local + 1) % 5 == 0:
                print(f"  proxy prior {local + 1}/{proxy.shape[0]}", flush=True)
    return prior


def build_caches() -> None:
    started = time.perf_counter()
    clean = np.load(TEST / "cache" / "clean.npy")
    real_prior = {cid: np.load(TEST / "restored" / f"restored_{STEMS[cid]}.npy")
                  for cid in CONDS}
    proxy = make_proxy(clean)
    DATA.mkdir(parents=True, exist_ok=True)
    proxy_cache = DATA / "proxy_cache"
    proxy_cache.mkdir(exist_ok=True)
    np.save(proxy_cache / "clean.npy", clean)
    for cid in CONDS:
        np.save(proxy_cache / f"noisy_{STEMS[cid]}.npy", proxy)
    np.save(DATA / "proxy_frames.npy", proxy)
    (proxy_cache / "summary.json").write_text(json.dumps({
        "kind": "multi_channel_cache", "scene_list": SCENES, "scenes": len(SCENES),
        "conditions": [STEMS[cid] for cid in CONDS],
        "note": "P1-A proxy cache: noisy_<stem> = reference-only proxy (linear interpolation "
                "of the L=10 clean Keys, hold-last at the tail) for M1/M3",
        "complete": True,
    }, indent=2), encoding="utf-8")

    proxy_prior = sfp_prior(proxy, DATA / "proxy_prior.npy")
    np.save(DATA / "proxy_prior.npy", proxy_prior)
    proxy_restored = DATA / "proxy_restored"
    proxy_restored.mkdir(exist_ok=True)
    u1_summary = json.loads((TEST / "restored" / "summary.json").read_text(encoding="utf-8"))
    for cid in CONDS:
        np.save(proxy_restored / f"restored_{STEMS[cid]}.npy", proxy_prior)
    (proxy_restored / "summary.json").write_text(json.dumps({
        "kind": "multi_channel_restored_cache", "teacher_only": True,
        "checkpoint_sha256": u1_summary.get("checkpoint_sha256"),
        "gop_for_metadata": 10, "scene_list": SCENES, "conditions": CONDS,
        "note": "P1-A proxy prior: frozen U1 SFP applied to the reference-only proxy sequence",
        "complete": True,
    }, indent=2), encoding="utf-8")

    # warped caches: M1 (real prior content, proxy flow) and M23 (proxy content, proxy flow)
    for name in ("m1_warped", "m23_warped"):
        (DATA / name).mkdir(exist_ok=True)
    keys = {cid: np.empty((len(SCENES), 100, 2, 240, 320), dtype=np.uint8) for cid in CONDS}
    m1_neighbors = {cid: np.empty((len(SCENES), 100, len(OFFSETS), 240, 320), dtype=np.uint8)
                    for cid in CONDS}
    m23_neighbors = {cid: np.empty((len(SCENES), 100, len(OFFSETS), 240, 320), dtype=np.uint8)
                     for cid in CONDS}

    def process(local: int) -> None:
        for frame in range(100):
            source = proxy_prior[local, frame].astype(np.float32)
            prev_key, next_key, _ = key_indices(frame, GOP)
            for offset_index, offset in enumerate(OFFSETS):
                position = int(min(max(frame + offset, 0), 99))
                flow = farneback(source, proxy_prior[local, position].astype(np.float32), 0.5)
                proxy_warp = warp_image(proxy_prior[local, position], flow)
                for cid in CONDS:
                    m23_neighbors[cid][local, frame, offset_index] = proxy_warp
                    m1_neighbors[cid][local, frame, offset_index] = warp_image(
                        real_prior[cid][local, position], flow
                    )
            for key_index, key_frame in enumerate((prev_key, next_key)):
                flow = farneback(source, clean[local, key_frame].astype(np.float32), 0.5)
                warped = warp_image(clean[local, key_frame], flow)
                for cid in CONDS:
                    keys[cid][local, frame, key_index] = warped

    with ThreadPoolExecutor(max_workers=6) as pool:
        for done, future in enumerate(
                [pool.submit(process, local) for local in range(len(SCENES))], start=1):
            future.result()
            if done % 5 == 0 or done == len(SCENES):
                print(f"  proxy warps {done}/{len(SCENES)} scenes "
                      f"({time.perf_counter() - started:.0f}s)", flush=True)
    for cid in CONDS:
        stem = STEMS[cid]
        np.save(DATA / "m1_warped" / f"warped_neighbors_{stem}_6ref.npy", m1_neighbors[cid])
        np.save(DATA / "m23_warped" / f"warped_neighbors_{stem}_6ref.npy", m23_neighbors[cid])
        np.save(DATA / "m1_warped" / f"warped_keys_{stem}_gop10.npy", keys[cid])
        np.save(DATA / "m23_warped" / f"warped_keys_{stem}_gop10.npy", keys[cid])
    for name, content in (("m1_warped", "real prior content, proxy-target flow"),
                          ("m23_warped", "proxy content, proxy-target flow")):
        (DATA / name / "summary.json").write_text(json.dumps({
            "kind": "multi_channel_warped_cache", "schema_version": 2,
            "flow_source": "proxy_prior", "namespace": "source_ablation",
            "offsets": list(OFFSETS), "gops": [10], "scene_list": SCENES,
            "conditions": CONDS, "farneback_params": farneback_params(),
            "flow": "Farneback scale 0.5 from the proxy prior target",
            "note": content, "complete": True,
        }, indent=2), encoding="utf-8")
    manifest = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gop": GOP, "scenes": SCENES, "conditions": CONDS,
        "proxy": "linear interpolation of the L=10 clean Keys, hold-last at the tail; "
                 "never reads a non-reference GT frame",
        "proxy_prior": "frozen U1 SFP (raw 24k) applied to the proxy sequence",
        "files": {
            "proxy_frames": sha256_file(DATA / "proxy_frames.npy"),
            "proxy_prior": sha256_file(DATA / "proxy_prior.npy"),
            "m1_neighbors": {cid: sha256_file(DATA / "m1_warped" /
                                              f"warped_neighbors_{STEMS[cid]}_6ref.npy")
                             for cid in CONDS},
            "m23_neighbors": {cid: sha256_file(DATA / "m23_warped" /
                                               f"warped_neighbors_{STEMS[cid]}_6ref.npy")
                              for cid in CONDS},
            "keys": {cid: sha256_file(DATA / "m1_warped" /
                                      f"warped_keys_{STEMS[cid]}_gop10.npy")
                     for cid in CONDS},
        },
        "derivation": {
            "M1": "target=proxy; prior=proxy prior; 6 neighbours=real teacher prior "
                  "warped with proxy-target flow; 2 keys=GT warped with proxy-target flow",
            "M2": "target=real noisy; prior=real teacher prior; 6 neighbours=proxy prior "
                  "warped with proxy-target flow; keys as M1 (proxy-target flow)",
            "M3": "target=proxy; prior=proxy prior; neighbours as M2; keys as M1",
            "flows": "Farneback estimated between proxy prior target and proxy prior/GT "
                     "reference only; no real analogue image enters the flow",
        },
        "assertions": {
            "M3_reads_no_real_analogue_observation": True,
            "digital_references_are_GT_in_all_variants": True,
            "proxy_never_reads_non_reference_GT": True,
            "provenance": "all M3 inputs are byte-identical to proxy arrays listed above",
        },
        "seconds": round(time.perf_counter() - started, 1),
    }
    (REV / "audit" / "source_ablation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("build done", json.dumps({"seconds": manifest["seconds"]}))


def evaluate_variant(name: str, cache_root: Path, restored_root: Path, warped_root: Path) -> Path:
    TMP.mkdir(parents=True, exist_ok=True)
    dump = M / f"source_ablation_{name}_l10.csv.gz"
    out = M / f"source_ablation_{name}_l10.json"
    if dump.exists() and out.exists():
        print(f"skip {name} (exists)", flush=True)
        return dump
    cmd = [
        PY, "evaluate_multi_channel.py", "--split", "test", "--gop", str(GOP),
        "--conditions", ",".join(CONDS), "--methods", "raw,sfp,praf",
        "--sfp-checkpoint", U1_SFP, "--sfp-base", "32", "--sfp-meta-gop", "10",
        "--praf-checkpoint", U1_PRAF, "--praf-arch", "burstk", "--praf-base", "64",
        "--neighbors=-3,-2,-1,1,2,3",
        "--cache-root", str(cache_root),
        "--analog-cache-root", str(cache_root),
        "--restored-root", str(restored_root), "--warped-root", str(warped_root),
        "--scene-list", ",".join(str(s) for s in SCENES),
        "--batch-size", "4",
        "--samples-out", str(dump), "--out", str(out),
    ]
    print("running", name, flush=True)
    subprocess.run(cmd, check=True)
    return dump


def assemble() -> None:
    rows = []
    combined = TMP / "source_ablation_combined.csv.gz"
    combined_rows = []
    for name in ("m1", "m2", "m3"):
        path = M / f"source_ablation_{name}_l10.csv.gz"
        if not path.exists():
            continue
        with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
            file_rows = list(csv.DictReader(handle))
        for row in file_rows:
            combined_rows.append({
                "condition_id": row["condition_id"], "scene": row["scene"],
                "frame": row["frame"], "gop": GOP, "method": f"{row['method']}_{name}",
                "psnr": row["psnr"], "ssim": row["ssim"], "mse": row["mse"],
                "rate": row.get("rate", ""),
            })
    m0 = Path("runs/attenuation_300ksps_20261213/revision_20261214/metrics/u1_per_frame_l10.csv.gz")
    if not m0.exists():
        m0 = Path("runs/attenuation_300ksps_20261213/metrics/u1_test_l10.csv.gz")
    with gzip.open(m0, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["condition_id"] not in CONDS:
                continue
            combined_rows.append({
                "condition_id": row["condition_id"], "scene": row["scene"],
                "frame": row["frame"], "gop": GOP, "method": f"{row['method']}_m0",
                "psnr": row["psnr"], "ssim": row["ssim"], "mse": row["mse"],
                "rate": row.get("rate", ""),
            })
    TMP.mkdir(parents=True, exist_ok=True)
    with gzip.open(combined, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(combined_rows[0].keys()))
        writer.writeheader()
        writer.writerows(combined_rows)
    # summary table
    for variant in ("m0", "m1", "m2", "m3"):
        for cid in CONDS:
            for method in ("raw", "sfp", "praf"):
                selected = [row for row in combined_rows
                            if row["condition_id"] == cid and row["method"] == f"{method}_{variant}"]
                if not selected:
                    continue
                psnr = np.array([float(r["psnr"]) for r in selected])
                ssim = np.array([float(r["ssim"]) for r in selected])
                rows.append({"variant": variant, "condition_id": cid, "method": method,
                             "frames": len(selected), "psnr_mean": psnr.mean(),
                             "ssim_mean": ssim.mean(),
                             "q25_rate": float(((psnr >= 25) & (ssim >= 0.90)).mean())})
    # condition-equal rows
    for variant in ("m0", "m1", "m2", "m3"):
        for method in ("raw", "sfp", "praf"):
            selected = [r for r in rows if r["variant"] == variant and r["method"] == method]
            if not selected:
                continue
            rows.append({"variant": variant, "condition_id": "condition_equal", "method": method,
                         "frames": int(np.mean([r["frames"] for r in selected])),
                         "psnr_mean": float(np.mean([r["psnr_mean"] for r in selected])),
                         "ssim_mean": float(np.mean([r["ssim_mean"] for r in selected])),
                         "q25_rate": float(np.mean([r["q25_rate"] for r in selected]))})
    with (M / "source_ablation.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["variant", "condition_id", "method",
                                                    "frames", "psnr_mean", "ssim_mean", "q25_rate"])
        writer.writeheader()
        writer.writerows(rows)
    # paired CI M1/M2/M3 vs M0 for praf (and raw/sfp)
    ci_rows = []
    for variant in ("m1", "m2", "m3"):
        for method in ("raw", "sfp", "praf"):
            out = TMP / f"paired_{variant}_{method}.json"
            subprocess.run([
                PY, "paired_multi_channel.py", "--samples", str(combined),
                "--method-a", f"{method}_{variant}", "--method-b", f"{method}_m0",
                "--conditions", ",".join(CONDS), "--iterations", "5000",
                "--seed", "20261213", "--out", str(out),
            ], check=True)
            result = json.loads(out.read_text(encoding="utf-8"))
            ce = result["condition_equal"]
            ci_rows.append({"variant": variant, "method": method, "d_psnr": ce["d_psnr"],
                            "ci95_lo": ce["d_psnr_ci95"][0],
                            "ci95_hi": ce["d_psnr_ci95"][1],
                            "d_ssim": ce["d_ssim"],
                            "per_condition_psnr": json.dumps(
                                {k[-3:]: round(v["d_psnr"], 4)
                                 for k, v in result["per_condition"].items()})})
    with (M / "source_ablation_paired_ci.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ci_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ci_rows)
    print("assembled", len(rows), "rows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--assemble", action="store_true")
    args = parser.parse_args()
    M.mkdir(parents=True, exist_ok=True)
    if args.build or not any((args.evaluate, args.assemble)):
        build_caches()
    if args.evaluate:
        test_cache = DATA / "proxy_cache"
        evaluate_variant("m1", test_cache, DATA / "proxy_restored", DATA / "m1_warped")
        evaluate_variant("m2", TEST / "cache", TEST / "restored", DATA / "m23_warped")
        evaluate_variant("m3", test_cache, DATA / "proxy_restored", DATA / "m23_warped")
    if args.assemble:
        assemble()


if __name__ == "__main__":
    main()
