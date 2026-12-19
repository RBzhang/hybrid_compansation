r"""Acceptance / anti-leakage tests for the 2026-12-19 robust-reference round."""

from __future__ import annotations

import csv
import gzip
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from robust_reference_build import farneback, sha256_file, warp_field, warp_image, warp_uint8, write_json
from robust_reference_data import StrictReferenceDataset, receiver_fields
from robust_reference_features import load_features
from robust_reference_metrics import aggregate, fuse_outputs, metrics_float, metrics_uint8
from robust_reference_reports import _bootstrap_weights, _idx_for, read_per_frame
from robust_reference_spec import (
    ALPHA_GRID,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    CLEAN,
    CONDITIONS,
    DATA,
    EXPECTED_PRAF_SHA,
    EXPECTED_SFP_SHA,
    FRAMES,
    OFFSETS,
    PRAF_CHECKPOINT,
    RAW_ANALOG,
    RUN,
    SCENES,
    SFP_CHECKPOINT,
    TEST_CONFIGS,
    U1_PRIOR,
    config_name,
    condition_of,
    digital_path,
    key_indices,
    keys_path,
    median_ref_path,
    nearest_analog_for_key,
    neighbors_path,
    praf_pred_path,
    prior_path,
    restored_ref_path,
    schedule,
    sfp_eval_path,
    temporal_ref_path,
)

LOG: list[str] = []
RESULTS: dict[str, bool] = {}


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS[name] = bool(condition)
    line = f"{'PASS' if condition else 'FAIL'} {name} {detail}"
    LOG.append(line)
    print(line, flush=True)


def read_gz(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


class PoisonArray:
    """Read-through memmap wrapper that raises if a forbidden frame is touched."""
    def __init__(self, base, forbidden):
        self.base = base; self.forbidden = forbidden; self.touched = []
    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) >= 2:
            local, frame = key[0], key[1]
            if isinstance(frame, (int, np.integer)) and self.forbidden(int(local), int(frame)):
                self.touched.append((local, frame))
                raise AssertionError(f"forbidden hidden-modality read {(local, frame)}")
        return self.base[key]


class ConstantArray:
    """Sentinel replacement for evaluation-only GT."""
    def __init__(self, base, value=0): self.base = base; self.value = value
    def __getitem__(self, key):
        return np.full_like(np.asarray(self.base[key]), self.value)


def main() -> None:
    # ---- T1 weights and frozen selections ---------------------------------
    t1 = sha256_file(SFP_CHECKPOINT) == EXPECTED_SFP_SHA and sha256_file(PRAF_CHECKPOINT) == EXPECTED_PRAF_SHA
    cfg = json.loads((RUN / "configs" / "val_calibration.json").read_text())
    t1 &= cfg["median_kernel"] == 3 and cfg["blend_weight"] == 1.0 and cfg["alpha_fixed"] == 0.75
    check("T1 frozen weights and val-selected configuration", t1,
          f"median={cfg['median_kernel']} w={cfg['blend_weight']} alpha={cfg['alpha_fixed']}")

    # ---- T2 explicit availability mask / counts ----------------------------
    mask = read_gz(RUN / "audit" / "availability_mask.csv.gz")
    ok = len(mask) == 6 * 2700
    counts = {}
    for key, gop in TEST_CONFIGS:
        rr = [r for r in mask if r["cfg"] == config_name(key, gop)]
        nk = sum(int(r["digital_allowed"]) for r in rr); na = sum(int(r["analog_raw_allowed"]) for r in rr)
        counts[config_name(key, gop)] = (na, nk)
        ok &= len(rr) == 2700 and nk == 27 * len(range(0, 100, gop)) and nk + na == 2700
        ok &= all(int(r["analog_raw_allowed"]) == int(r["sfp_prior_allowed"]) == int(r["visible_side"] == "A_analog") for r in rr)
        ok &= all(int(r["digital_allowed"]) == int(r["receiver_json_allowed"]) == int(r["visible_side"] == "K_digital") for r in rr)
        ok &= all(int(r["gt_allowed_for_online"]) == 0 for r in rr)
    check("T2 explicit K/A availability mask", ok, json.dumps(counts))

    # ---- T3 strict A-only prior ---------------------------------------------
    prev_prior = np.load(U1_PRIOR, mmap_mode="r")
    ok = True
    for split in ("val", "test"):
        pr = np.load(prior_path(split), mmap_mode="r")
        rows = np.asarray(SCENES[split], dtype=np.int64)
        for local in range(len(rows)):
            for f in range(100):
                if f % 20 == 0:
                    ok &= bool(np.all(pr[local, f] == 0))
                else:
                    ok &= bool(np.array_equal(pr[local, f], np.asarray(prev_prior[int(rows[local]), f])))
    check("T3 SFP prior is frozen teacher-only at A, zero sentinel elsewhere", ok,
          "frame%20==0 zero; other frames byte-equal to frozen U1 prior; per-schedule masks retested by loader")

    # ---- T4 D1/T/R formulas and boundary rule --------------------------------
    ok = True; details = []
    for key, gop in TEST_CONFIGS:
        D = np.load(digital_path("test", key), mmap_mode="r"); D1 = np.load(median_ref_path("test", key), mmap_mode="r")
        T = np.load(temporal_ref_path("test", gop), mmap_mode="r"); R = np.load(restored_ref_path("test", key, gop), mmap_mode="r")
        pr = np.load(prior_path("test"), mmap_mode="r")
        for local, f in ((0, 0), (26, 1), (10, 97)):
            ok &= bool(np.array_equal(D1[local, f], cv2.medianBlur(np.asarray(D[local, f]), 3)))
        ok &= bool(np.array_equal(T[local, 0], pr[local, 1]))  # k=0 unique legal future A1, right hold
        kf = [f for f in range(100) if f % gop == 0]
        ok &= bool(np.array_equal(R[:, kf], D1[:, kf]))
        ok &= bool(np.all(R[:, [f for f in range(100) if f % gop != 0]] == 0))
        ok &= int(np.any(R[:, kf] != D[:, kf])) == 1  # repaired differs from raw D
        details.append(f"{config_name(key,gop)}: K={len(kf)}")
    # Recompute an interior midpoint T for one real sample.
    gop = 10; pr = np.load(prior_path("test"), mmap_mode="r"); T = np.load(temporal_ref_path("test", gop), mmap_mode="r")
    left, right = nearest_analog_for_key(10, gop); sl = np.asarray(pr[0, left], dtype=np.float32); sr = np.asarray(pr[0, right], dtype=np.float32)
    flr = farneback(sl, sr, .5); frl = farneback(sr, sl, .5)
    cL = float(np.mean(np.exp(-np.sqrt(((flr + warp_field(frl, flr)) ** 2).sum(-1)))))
    cR = float(np.mean(np.exp(-np.sqrt(((frl + warp_field(flr, frl)) ** 2).sum(-1)))))
    rec = np.clip(np.rint(cL / (cL + cR) * warp_image(sl, .5 * flr) + cR / (cL + cR) * warp_image(sr, .5 * frl)), 0, 255).astype(np.uint8)
    ok &= bool(np.array_equal(T[0, 10], rec))
    check("T4 D1 / temporal prior / restored-reference formulas", ok, "; ".join(details) + "; T interior mid-flow exact")

    # ---- T5 actual Farneback recompute and provenance hashes ----------------
    ok = True; ncheck = 0; hashes = {}
    rng = np.random.default_rng(20261219)
    for key, gop in TEST_CONFIGS:
        pr = np.load(prior_path("test"), mmap_mode="r")
        for variant in ("D", "D1", "R"):
            ks = np.load(keys_path("test", key, gop, variant), mmap_mode="r")
            p = keys_path("test", key, gop, variant).with_suffix(".json")
            summ = json.loads(p.read_text()); actual_hash = sha256_file(keys_path("test", key, gop, variant))
            ok &= actual_hash == summ["sha256"] and summ["variant"] == variant and summ["L"] == gop
            hashes[(config_name(key, gop), variant)] = actual_hash
            if variant == "D":
                source = np.load(digital_path("test", key), mmap_mode="r")
            elif variant == "D1":
                source = np.load(median_ref_path("test", key), mmap_mode="r")
            else:
                source = np.load(restored_ref_path("test", key, gop), mmap_mode="r")
            for _ in range(2):
                local = int(rng.integers(0, 27)); target = int(rng.choice([f for f in range(100) if f % gop != 0]))
                pk, nk, _ = key_indices(target, gop)
                for ki, kf in enumerate((pk, nk)):
                    flow = farneback(np.asarray(pr[local, target], dtype=np.float32),
                                     np.asarray(source[local, kf], dtype=np.float32), .5)
                    rec = warp_uint8(np.asarray(source[local, kf]), flow)
                    ok &= bool(np.array_equal(ks[local, target, ki], rec)); ncheck += 1
            ok &= bool(np.all(ks[:, np.asarray([f for f in range(100) if f % gop == 0])] == 0))
    # T8 correction: compare actual SHA values. At val-fixed w=1, D1 and R are
    # intentionally identical, while D differs from both and each variant's
    # hashes must be distinct across the six configurations.
    ok &= len(set(hashes.values())) == 12
    for variant in ("D", "D1", "R"):
        ok &= len({hashes[(config_name(k, g), variant)] for k, g in TEST_CONFIGS}) == 6
    for key, gop in TEST_CONFIGS:
        ok &= hashes[(config_name(key, gop), "D")] != hashes[(config_name(key, gop), "R")]
        ok &= hashes[(config_name(key, gop), "D")] != hashes[(config_name(key, gop), "D1")]
        ok &= hashes[(config_name(key, gop), "D1")] == hashes[(config_name(key, gop), "R")]
    check("T5 key provenance/hash + actual Farneback/warp recompute", ok,
          f"{ncheck} exact samples; 12 unique hashes over 18 arrays (R==D1 intentionally at w=1); no stale D reuse; T8 compares hash values")

    # ---- T6 hidden-modality sentinel invariance: actual loader + frozen PRAF
    ds = StrictReferenceDataset("test", "3M", 10, "D")
    choices = [next(i for i, r in enumerate(ds.records) if r[0] == 0 and r[2] == f) for f in (1, 9, 99)]
    orig = [ds[i] for i in choices]
    ds_p = StrictReferenceDataset("test", "3M", 10, "D")
    ds_p.prior = PoisonArray(ds_p.prior, lambda local, frame: frame % 10 == 0)
    ds_p.base_neighbors = PoisonArray(ds_p.base_neighbors, lambda local, frame: frame % 10 == 0)
    ds_p.keys = PoisonArray(ds_p.keys, lambda local, frame: frame % 10 == 0)
    ds_p.clean = ConstantArray(ds_p.clean, 0)  # GT replaced by sentinel: evaluation-only field
    poison = [ds_p[i] for i in choices]
    unchanged = all(all(torch.equal(orig[j][k], poison[j][k]) for k in ("noisy", "prior", "neighbors", "keys", "meta"))
                    for j in range(len(choices)))
    unchanged &= not any(getattr(a, "touched", []) for a in (ds_p.prior, ds_p.base_neighbors, ds_p.keys))
    from robust_reference_infer import load_praf
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_praf(device)
    def infer_items(items):
        noisy = torch.stack([x["noisy"] for x in items]).float().div_(255.).to(device)
        prior = torch.stack([x["prior"] for x in items]).float().div_(255.).to(device)
        nb = torch.stack([x["neighbors"] for x in items]).float().div_(255.).to(device)
        ky = torch.stack([x["keys"] for x in items]).float().div_(255.).to(device)
        meta = torch.stack([x["meta"] for x in items]).to(device)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            return model(noisy, nb, ky, meta, prior=prior)["restored"].float().clamp(0, 1).cpu().numpy()
    out_o = infer_items(orig); out_p = infer_items(poison)
    unchanged &= bool(np.array_equal(out_o, out_p)) and np.isfinite(out_o).all() and out_o.min() >= 0 and out_o.max() <= 1
    check("T6 hidden K analog/prior/features and GT sentinels: real loader+model invariance", unchanged,
          f"3 A samples; poisoned GT/K-prior/K-neighbor/K-key-target arrays never touched; output maxdiff={np.abs(out_o-out_p).max():.3g}")

    # ---- T7 alpha=0/1 exact and invalid inputs -------------------------------
    rr = np.random.default_rng(7); S = rr.random((16, 24, 32), dtype=np.float32); P = rr.random((16, 24, 32), dtype=np.float32)
    ok = np.array_equal(fuse_outputs(S, P, np.zeros(len(S), np.float32)), S)
    ok &= np.array_equal(fuse_outputs(S, P, np.ones(len(S), np.float32)), P)
    ok &= np.array_equal(fuse_outputs(S, P, np.float32(0)), S)
    ok &= np.array_equal(fuse_outputs(S, P, np.float32(1)), P)
    mix = fuse_outputs(S, P, np.linspace(0, 1, len(S), dtype=np.float32))
    ok &= np.isfinite(mix).all() and mix.min() >= 0 and mix.max() <= 1
    empty = fuse_outputs(np.empty((0, 24, 32), np.float32), np.empty((0, 24, 32), np.float32), np.empty(0, np.float32))
    ok &= empty.shape == (0, 24, 32)
    rejected = 0
    for bad in (np.array([-0.1]), np.array([1.1]), np.array([np.nan]), np.array([np.inf])):
        try:
            fuse_outputs(S[:1], P[:1], bad)
        except ValueError:
            rejected += 1
    try:
        fuse_outputs(S[:1], P[:2], np.array([.5]))
    except ValueError:
        rejected += 1
    ok &= rejected == 5
    check("T7 alpha interpolation identities and edge cases", ok, "alpha=0/1 bit-exact; empty batch; NaN/Inf/out-of-range/shape rejected")

    # ---- T8 alignment direction synthetic translation ------------------------
    # Builder inputs are float32 copies of uint8 pixels in [0,255] (not [0,1]).
    # Farneback's intensity-gradient scale is tuned to that real input range.
    tgt = np.zeros((240, 320), np.float32); refim = np.zeros_like(tgt)
    cv2.rectangle(tgt, (70, 70), (140, 150), 217, -1); cv2.circle(tgt, (210, 110), 24, 166, -1)
    M = np.float32([[1, 0, 5], [0, 1, 3]]); refim = cv2.warpAffine(tgt, M, (320, 240), borderValue=0)
    flow = farneback(tgt, refim, .5); aligned = np.clip(warp_image(refim, flow), 0, 255)
    mse_before = float(np.mean((refim - tgt) ** 2)); mse_after = float(np.mean((aligned - tgt) ** 2))
    ok = mse_after < mse_before * .15
    check("T8 Farneback/warp direction on synthetic translation", ok, f"MSE {mse_before:.5f} -> {mse_after:.6f}; same actual functions used by builder")

    # ---- T9 receiver metadata / gate files are truly receiver-visible -------
    rv = receiver_fields("3M", 243, 1)
    raw = json.loads((condition_of("3M").raw_dir() / "243" / "00000001.json").read_text())
    ok = abs(rv["frame_correlation"] - float(raw["frame_correlation"])) < 1e-12
    ok &= rv["predicted_rows_n"] == len(raw["predicted_rows"]) and rv["row_sync_false_n"] == sum(not x for x in raw["row_sync_ok"])
    for variant in ("D", "D1"):
        g = json.loads((RUN / "configs" / f"gate_{variant}.json").read_text())
        ok &= set(g["groups"]) == {"metadata_only", "image_only", "combined"} and g["selected_group"] == "combined"
        X, names, _, _ = load_features("test", "3M", 10, variant)
        ok &= np.isfinite(X).all()
    # Actual alphas from delivered rows are bounded and non-constant for H1.
    pf = RUN / "per_frame.csv.gz"
    if pf.exists():
        rows = read_gz(pf)
        for arm in ("H1_D+gate(PRAF(D))", "H5_R+gate(PRAF(R))"):
            aa = [float(r["alpha"]) for r in rows if r["cfg"] == "3M_L10" and r["arm"] == arm and r["alpha"] not in ("", "nan")]
            ok &= len(aa) == 2430 and all(math.isfinite(a) and 0 <= a <= 1 for a in aa)
        aa = [float(r["alpha"]) for r in rows if r["cfg"] == "3M_L10" and r["arm"] == "H1_D+gate(PRAF(D))" and r["alpha"] not in ("", "nan")]
        ok &= float(np.std(aa)) > 1e-5
    check("T9 receiver metadata and gate provenance/alpha bounds", ok,
          "JSON fields match raw; 3 feature sets present; test alphas finite [0,1] and H1 non-constant")

    # ---- T10 delivered arms / identity / metrics identities -----------------
    if not pf.exists():
        check("T10 delivered per-frame completeness and arm identities", False, "per_frame.csv.gz missing")
    else:
        rows = read_gz(pf)
        ok = len(rows) == 6 * 18 * 2700
        lookup = {}
        for r in rows:
            lookup[(r["cfg"], r["arm"], r["scene"], int(r["frame"]))] = r
        ok &= len(lookup) == len(rows)
        for key, gop in TEST_CONFIGS:
            cfg = config_name(key, gop)
            for arm in {r["arm"] for r in rows if r["cfg"] == cfg}:
                ids = [(r["scene"], int(r["frame"])) for r in rows if r["cfg"] == cfg and r["arm"] == arm]
                ok &= len(ids) == 2700 and len(set(ids)) == 2700
                ok &= {s for s, _ in ids} == {f"{i:03d}" for i in range(243, 270)}
                ok &= all(int(r["is_reference"]) == int(int(r["frame"]) % gop == 0) for r in rows if r["cfg"] == cfg and r["arm"] == arm)
            # identities by construction
            def same(a, b, subset):
                for sc in range(243, 270):
                    for fr in range(100):
                        if not subset(fr):
                            continue
                        ra, rb = lookup[(cfg, a, f"{sc:03d}", fr)], lookup[(cfg, b, f"{sc:03d}", fr)]
                        if any(ra[k] != rb[k] for k in ("mse", "psnr", "ssim")):
                            return False
                return True
            ok &= same("F0_original_PRAF", "H0_D+PRAF(D)", lambda f: True)
            ok &= same("F3_dynamic_gate", "H1_D+gate(PRAF(D))", lambda f: True)
            ok &= same("H4_R+PRAF(R)", "H6_D1+PRAF(D1)", lambda f: True)
            ok &= same("H2_R+PRAF(D)", "H0_D+PRAF(D)", lambda f: f % gop != 0)
            ok &= same("H3_D+PRAF(R)", "H0_D+PRAF(D)", lambda f: f % gop == 0)
            ok &= same("H4_R+PRAF(R)", "H5_R+gate(PRAF(R))", lambda f: f % gop == 0)
        # ideal lossless reference slots
        i0 = [lookup[(config_name(k, g), "I0_GT+PRAF(GT)", f"{sc:03d}", fr)] for k, g in TEST_CONFIGS[:1]
              for sc in range(243, 270) for fr in range(0, 100, g)]
        ok &= all(r["mse"] == "0.000000000000" and r["ssim"] == "1.000000" and r["psnr"] == "" and r["psnr_infinite"] == "1" for r in i0)
        check("T10 per-frame completeness, exact arm composition identities, lossless I0", ok,
              f"{len(rows)} rows; 6 configs x 18 arms x 2700; H2/H3/H4/H5/H6/F identities verified")

        # ---- T11 aggregate identities ---------------------------------------
        full = {r["cfg"] + "|" + r["arm"]: r for r in read_gz(RUN / "nonreference_only.csv")}
        ref = {r["cfg"] + "|" + r["arm"]: r for r in read_gz(RUN / "reference_only.csv")}
        allrows = {r["cfg"] + "|" + r["arm"]: r for r in read_gz(RUN / "full_video.csv")}
        ok = len(allrows) == 108 and len(full) == 108 and len(ref) == 108
        for k, r in allrows.items():
            cfg, arm = k.split("|"); a = lookup
            ar = [x for x in rows if x["cfg"] == cfg and x["arm"] == arm]
            mse_all = np.array([float(x["mse"]) for x in ar]); msa = np.array([float(x["mse"]) for x in ar if x["is_reference"] == "1"])
            mna = np.array([float(x["mse"]) for x in ar if x["is_reference"] == "0"])
            ok &= len(msa) + len(mna) == 2700
            combined = (msa.sum() + mna.sum()) / 2700
            ok &= abs(combined - float(r["mean_mse"])) < 3e-11
            ok &= abs(-10 * math.log10(combined) - float(r["pooled_psnr"])) < 2e-5
            ok &= abs(float(full[k]["mean_mse"]) - mna.mean()) < 2e-11 and abs(float(ref[k]["mean_mse"]) - msa.mean()) < 2e-11
            ok &= int(r["frames"]) == 2700 and int(full[k]["frames"]) + int(ref[k]["frames"]) == 2700
            ok &= abs(float(r["ssim_mean_allframes"]) - (float(full[k]["ssim_mean_allframes"]) * len(mna) + float(ref[k]["ssim_mean_allframes"]) * len(msa)) / 2700) < 2e-6
        check("T11 full/reference/nonreference aggregation identities", ok,
              "MSE split sums, pooled PSNR from mean MSE, SSIM weighted identity; N=2700 with K/A split exact")

        # ---- T12 paired bootstrap reproducibility ----------------------------
        paired = read_gz(RUN / "paired_ci.csv")
        ok = len(paired) > 0 and all(int(r["bootstrap_draws"]) == BOOTSTRAP_DRAWS and int(r["bootstrap_seed"]) == BOOTSTRAP_SEED for r in paired)
        finite_ci = [r for r in paired if r["pooled_psnr_ci_low"] not in ("", "nan", "inf", "-inf")
                     and r["pooled_psnr_ci_high"] not in ("", "nan", "inf", "-inf")]
        ok &= all(float(r["pooled_psnr_ci_low"]) <= float(r["pooled_psnr_ci_high"]) for r in finite_ci)
        # Pure lossless reference sets must be explicitly blank, never a made-up finite dB.
        ok &= all(r["pooled_psnr_ci_low"] == "" for r in paired
                  if r["arm_a"] == "I0_GT+PRAF(GT)" and r["set"] == "reference")
        W = _bootstrap_weights()
        checks = [r for r in paired if r["set"] in ("all", "nonreference") and r["contrast"] in ("H1-H0", "H4-H0", "H4-B3", "H5-H4")]
        max_ci_err = 0.0
        for r in checks:
            cfg = r["cfg"]; idx = _idx_for(cfg, r["set"])
            def arr(arm, metric):
                return np.array([float(lookup[(cfg, arm, f"{sc:03d}", fr)][metric]) for sc in range(243, 270) for fr in range(100)])[idx]
            # per-frame CSV rounds MSE to 12 decimals; same as report's read_per_frame
            ma = arr(r["arm_a"], "mse").reshape(27, -1).sum(1); mb = arr(r["arm_b"], "mse").reshape(27, -1).sum(1)
            wa = W @ ma; wb = W @ mb; ca = W @ np.full(27, len(idx) / 27)
            boot = -10 * np.log10(wa / ca) - (-10 * np.log10(wb / ca))
            lo, hi = np.percentile(boot, [2.5, 97.5]); est = float(r["pooled_psnr_diff"])
            max_ci_err = max(max_ci_err, abs(lo - float(r["pooled_psnr_ci_low"])), abs(hi - float(r["pooled_psnr_ci_high"])))
            ok &= abs((-10 * np.log10(ma.sum() / len(idx))) - float(r["pooled_psnr_a"])) < 1e-8
            ok &= abs(est - (float(r["pooled_psnr_a"]) - float(r["pooled_psnr_b"]))) < 1e-8
        ok &= max_ci_err < 2e-7
        check("T12 scene-cluster pooled-PSNR bootstrap reproducible", ok,
              f"{len(paired)} rows; 5000 draws seed=20261213; recomputed {len(checks)} primary contrasts max CI err={max_ci_err:.3g} dB")

    # ---- T13 slot audit / sources (full configs) ----------------------------
    sp = RUN / "audit" / "slot_audit.csv.gz"
    if sp.exists():
        sr = read_gz(sp)
        expected = 3 * 27 * 8 * sum(100 - len(range(0, 100, g)) for _, g in TEST_CONFIGS)
        ok = len(sr) == expected
        ok &= all(r["flow_target_kind"] == "SFP_prior_at_A" and r["flow_method"] == "Farneback" for r in sr)
        ok &= all(int(r["target_frame"]) % int(r["L"]) != 0 for r in sr)
        for r in sr:
            l = int(r["L"]); src = int(r["source_frame"]); kind = r["slot_kind"]
            if kind == "neighbor_at_K_replaced":
                ok &= src % l == 0 and r["replaced_by_key_cache"] == "1" and r["source_kind"] == f"K_{r['variant']}_digital_reference"
            elif kind == "neighbor_at_A":
                ok &= src % l != 0 and r["source_kind"] == "A_legal_sfp_prior" and r["replaced_by_key_cache"] == "0"
            elif kind == "key_reference":
                ok &= src % l == 0 and r["source_kind"] == f"K_{r['variant']}_digital_reference"
            else:
                ok = False
        ok &= all(int(r["lookahead_frames"]) >= 0 and int(r["lookahead_frames"]) < int(r["L"]) + 3 for r in sr)
        check("T13 full-config per-slot source/flow/mask audit", ok, f"{len(sr)} rows = 3 variants x 6 configs x all A targets x 8 slots")
    else:
        check("T13 full-config per-slot source/flow/mask audit", False, "slot_audit.csv.gz missing")

    # ---- T14 full prediction equality R vs D1 (selected w=1) -----------------
    ok = True; pairs = 0
    for key, gop in TEST_CONFIGS:
        a = praf_pred_path("test", key, gop, "D1"); b = praf_pred_path("test", key, gop, "R")
        ok &= a.exists() and b.exists() and sha256_file(a) == sha256_file(b)
        if a.exists() and b.exists():
            aa = np.load(a, mmap_mode="r"); bb = np.load(b, mmap_mode="r"); ok &= bool(np.array_equal(aa, bb)); pairs += 1
    check("T14 separately built R-reference predictions equal D1 at val-fixed w=1", ok,
          f"{pairs}/6 test configs byte-identical; negative result: fixed analog blend selected away by val")

    (RUN / "audit").mkdir(parents=True, exist_ok=True)
    log_text = "\n".join(LOG) + "\n"
    (RUN / "audit" / "tests.log").write_text(log_text, encoding="utf-8")
    # *.log is git-ignored; archive the same real test log under a tracked suffix.
    (RUN / "audit" / "tests_output.txt").write_text(log_text, encoding="utf-8")
    write_json(RUN / "audit" / "tests_summary.json",
               {"tests": RESULTS, "all_pass": all(RESULTS.values()), "n_tests": len(RESULTS)})
    print("ALL PASS" if all(RESULTS.values()) else "SOME FAILED", len(RESULTS), flush=True)
    if not all(RESULTS.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
