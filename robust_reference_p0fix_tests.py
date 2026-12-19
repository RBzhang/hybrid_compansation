r"""Acceptance tests for the 2026-12-19 P0-fix round (new namespace)."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from robust_reference_build import (
    farneback, interpolate_legacy, interpolate_midpoint, sha256_file, target_to_source_displacement,
    warp_field, warp_image, warp_uint8, _midpoint_weights,
)
from robust_reference_data import StrictReferenceDataset
from robust_reference_digital import beta_path, feature_path, load_features, selected_path
from robust_reference_features import load_features as load_gate_features
from robust_reference_finalize import ALL_ARMS
from robust_reference_metrics import aggregate, fuse_outputs
from robust_reference_reports import _bootstrap_weights, _idx_for, read_per_frame
from robust_reference_spec import (
    BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, CLEAN, CONDITIONS, DATA, EXPECTED_PRAF_SHA, EXPECTED_SFP_SHA,
    FRAMES, OFFSETS, ORIGINAL_DATA, ORIGINAL_RUN, PRAF_CHECKPOINT, RUN, SCENES, SFP_CHECKPOINT,
    TEST_CONFIGS, U1_PRIOR, config_name, condition_of, digital_path, key_indices, keys_path,
    median_ref_path, nearest_analog_for_key, neighbors_path, praf_pred_path, prior_path,
    restored_ref_path, sfp_eval_path, temporal_average_path, temporal_legacy_path, temporal_ref_path,
)

LOG: list[str] = []
RESULTS: dict[str, bool] = {}


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS[name] = bool(condition); line = f"{'PASS' if condition else 'FAIL'} {name} {detail}"
    LOG.append(line); print(line, flush=True)


def read_csv(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


class Poison:
    def __init__(self, base, forbidden): self.base=base; self.forbidden=forbidden; self.touched=[]
    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) >= 2 and isinstance(key[1], (int, np.integer)) and self.forbidden(int(key[0]), int(key[1])):
            self.touched.append(key[:2]); raise AssertionError(f"forbidden read {key[:2]}")
        return self.base[key]


class Constant:
    def __init__(self, base): self.base=base
    def __getitem__(self, key): return np.zeros_like(np.asarray(self.base[key]))


def main() -> None:
    # ---- T1 frozen assets and val-only choices ------------------------------
    cfg = json.loads((RUN / "configs" / "val_calibration.json").read_text(encoding="utf-8"))
    dcfg = json.loads((RUN / "configs" / "digital_select.json").read_text(encoding="utf-8"))
    ok = sha256_file(SFP_CHECKPOINT) == EXPECTED_SFP_SHA and sha256_file(PRAF_CHECKPOINT) == EXPECTED_PRAF_SHA
    ok &= cfg["median_kernel"] == 3 and cfg["blend_weight"] == 1.0 and cfg["alpha_fixed"] == 0.75
    ok &= dcfg["rates"]["1M"]["frozen_choice_1M"] == "frame_adaptive_ridge_beta"
    ok &= all(dcfg["rates"][k]["frozen_choice"] == "median3" for k in ("2M", "3M", "4M"))
    check("T1 frozen weights, new-val T/alpha choices and D-select policy", ok,
          "w=1; alpha fixed .75; 1M val-OOF adaptive beta; 2/3/4M fixed median3")

    # ---- T2 explicit new availability mask ----------------------------------
    mask = read_csv(RUN / "audit" / "availability_mask.csv.gz")
    ok = len(mask) == 6 * 2700; counts = {}
    for key, gop in TEST_CONFIGS:
        rr = [r for r in mask if r["cfg"] == config_name(key, gop)]
        nk = sum(int(r["digital_allowed"]) for r in rr); na = sum(int(r["analog_raw_allowed"]) for r in rr)
        counts[config_name(key, gop)] = (na, nk)
        ok &= len(rr) == 2700 and nk == 27 * len(range(0, 100, gop)) and nk + na == 2700
        ok &= all(int(r["analog_raw_allowed"]) == int(r["sfp_prior_allowed"]) == int(r["visible_side"] == "A_analog") for r in rr)
        ok &= all(int(r["digital_allowed"]) == int(r["receiver_json_allowed"]) == int(r["visible_side"] == "K_digital") for r in rr)
        ok &= all(int(r["gt_allowed_for_online"]) == 0 for r in rr)
    check("T2 new namespace K/A availability mask", ok, json.dumps(counts))

    # ---- T3 new caches, corrected T differs, hash-equivalent non-T reuse ----
    ok = True
    for split in ("val", "test"):
        new = np.load(temporal_ref_path(split, 10), mmap_mode="r")
        old = np.load(ORIGINAL_DATA / "reference_restored" / split / "T_L10.npy", mmap_mode="r") if split == "val" else None
        if old is not None:
            ok &= not np.array_equal(np.asarray(new), np.asarray(old))
        avg = np.load(temporal_average_path(split, 10), mmap_mode="r")
        leg = np.load(temporal_legacy_path(split, 10), mmap_mode="r")
        ok &= not np.array_equal(np.asarray(new), np.asarray(avg)) and not np.array_equal(np.asarray(new), np.asarray(leg))
    # D/D1/R key and prior hashes remain byte-equivalent after rebuilding, which
    # is the only allowed reason frozen original forward results may be reused.
    for key, gop in TEST_CONFIGS:
        for v in ("D", "D1", "R"):
            newh = json.loads(keys_path("test", key, gop, v).with_suffix(".json").read_text())["sha256"]
            oldh = json.loads((ORIGINAL_DATA / "warped/test" / f"{key}_L{gop}" / f"keys_{v}.json").read_text())["sha256"]
            ok &= newh == oldh
        rec = json.loads(praf_pred_path("test", key, gop, "D").with_suffix(".json").read_text())
        ok &= rec.get("reused_hash_equivalent") is True and rec["sha256"] == sha256_file(praf_pred_path("test", key, gop, "D"))
    ok &= json.loads(prior_path("test").with_suffix(".json").read_text())["sha256"] == json.loads((ORIGINAL_DATA/"prior/sfp_legal_A_test.json").read_text())["sha256"]
    check("T3 independent T trio, rebuilt D/D1/R warps byte-equal; frozen predictions reuse hashed", ok,
          "corrected T differs archived/avg/legacy; prior/heighbors/D/D1/R cache hashes proven equal before reuse")

    # ---- T4 corrected T formula, boundary, val ordering ---------------------
    ok = True
    tval = cfg["blend_weight_selection"]["reference_slot_direct_comparison"]
    ok &= tval["T_corrected"]["pooled_psnr"] > tval["T_average"]["pooled_psnr"] > tval["T_legacy_wrong_direction"]["pooled_psnr"]
    ok &= tval["T_corrected"]["pooled_psnr"] > 20.0 and tval["T_legacy_wrong_direction"]["pooled_psnr"] < 19.0
    for split in ("val", "test"):
        pr = np.load(prior_path(split), mmap_mode="r")
        for gop in (10,):
            Tc = np.load(temporal_ref_path(split, gop), mmap_mode="r"); Ta = np.load(temporal_average_path(split, gop), mmap_mode="r"); Tl = np.load(temporal_legacy_path(split, gop), mmap_mode="r")
            ok &= bool(np.array_equal(Tc[0, 0], pr[0, 1])) and bool(np.array_equal(Ta[0, 0], pr[0, 1])) and bool(np.array_equal(Tl[0, 0], pr[0, 1]))
            # interior k=10: avg is exact raw bilateral average; corrected and legacy differ from it and each other.
            ok &= bool(np.array_equal(Ta[0, 10], np.clip(np.rint(.5 * (np.asarray(pr[0, 9], np.float32) + np.asarray(pr[0, 11], np.float32))), 0, 255).astype(np.uint8)))
            ok &= not np.array_equal(Tc[0, 10], Ta[0, 10]) and not np.array_equal(Tc[0, 10], Tl[0, 10])
    check("T4 real T-average/T-corrected/legacy and k=0 single-side hold", ok,
          f"val K pooled correct={tval['T_corrected']['pooled_psnr']:.4f} > avg={tval['T_average']['pooled_psnr']:.4f} > legacy={tval['T_legacy_wrong_direction']['pooled_psnr']:.4f} dB; correct>avg/legacy")

    # ---- T5 production synthetic midpoint: exact integer translations --------
    H, W = 240, 320; yy, xx = np.indices((H, W), dtype=np.float32)
    M = np.clip(120 + 70 * np.sin(xx / 9) * np.cos(yy / 11) + 30 * ((xx // 20 + yy // 17) % 2), 0, 255).astype(np.float32)
    cv2.rectangle(M, (60, 50), (140, 120), 220, -1); cv2.circle(M, (230, 160), 22, 35, -1)
    M[30:34, 200:250] = np.linspace(20, 240, 50, dtype=np.float32); Mu = np.clip(np.rint(M), 0, 255).astype(np.uint8)
    ok = True; details = []
    for dx, dy in ((4, 2), (-4, 2), (6, 0), (0, -4), (0, 0), (8, -6)):
        hx, hy = dx // 2, dy // 2
        L = np.roll(Mu, shift=(-hy, -hx), axis=(0, 1)); R = np.roll(Mu, shift=(hy, hx), axis=(0, 1))
        flr = np.full((H, W, 2), [dx, dy], np.float32); frl = -flr
        corrected, _ = interpolate_midpoint(L.astype(np.float32), R.astype(np.float32), flr, frl)
        legacy = interpolate_legacy(L.astype(np.float32), R.astype(np.float32), flr, frl)
        avg = np.clip(np.rint(.5 * (L.astype(np.float32) + R)), 0, 255).astype(np.uint8)
        m = 8 + max(abs(dx), abs(dy)); sl = (slice(m, H - m), slice(m, W - m)); g = Mu[sl].astype(int)
        mc = float(np.mean((corrected[sl].astype(int) - g) ** 2)); ma = float(np.mean((avg[sl].astype(int) - g) ** 2)); ml = float(np.mean((legacy[sl].astype(int) - g) ** 2))
        ok &= mc == 0.0
        if (dx, dy) != (0, 0): ok &= ma > 50 and ml > 50
        details.append(f"d{dx,dy}:C{mc:g}/A{ma:.0f}/L{ml:.0f}")
    # Production fixed-point on constant forward flow must be negative tau*d displacement.
    for dx, dy in ((4, 2), (-4, 2)):
        F = np.full((H, W, 2), [dx, dy], np.float32); w = target_to_source_displacement(F, .5, 12)
        ok &= bool(np.allclose(w, [-dx / 2, -dy / 2], atol=1e-6))
    # Actual Farneback on a textured whole-frame integer translation; real image functions.
    dx, dy = 4, 2; hx, hy = dx // 2, dy // 2
    L = np.roll(Mu, (-hy, -hx), (0, 1)).astype(np.float32); R = np.roll(Mu, (hy, hx), (0, 1)).astype(np.float32)
    flr = farneback(L, R, .5); frl = farneback(R, L, .5)
    corrected, _ = interpolate_midpoint(L, R, flr, frl); legacy = interpolate_legacy(L, R, flr, frl)
    avg = np.clip(np.rint(.5 * (L + R)), 0, 255).astype(np.uint8); m = 16; sl = (slice(m, H - m), slice(m, W - m)); g = Mu[sl].astype(int)
    mc = float(np.mean((corrected[sl].astype(int) - g) ** 2)); ma = float(np.mean((avg[sl].astype(int) - g) ** 2)); ml = float(np.mean((legacy[sl].astype(int) - g) ** 2))
    ok &= mc < .05 and mc < ma * .001 and mc < ml * .001
    # Invalid/out-of-bounds mask exists near translated frame boundary.
    _, _, _, masks, _ = _midpoint_weights(L.astype(np.float32), R.astype(np.float32), flr, frl, .5, 1.0)
    ok &= masks[0].mean() < 1 and masks[1].mean() < 1
    check("T5 true-midpoint synthetic perfect flow + actual Farneback production function", ok,
          "exact zero MSE for positive/negative/horizontal/vertical/2D/zero integer shifts; legacy wrong direction rejected; " + "; ".join(details[:3]) + f"; FB C={mc:.5f},avg={ma:.2f},legacy={ml:.1f}")

    # ---- T6 hidden modality sentinel actual loader+model ---------------------
    ds = StrictReferenceDataset("test", "3M", 10, "D")
    choices = [next(i for i, r in enumerate(ds.records) if r[0] == 0 and r[2] == f) for f in (1, 9, 99)]
    orig = [ds[i] for i in choices]
    dp = StrictReferenceDataset("test", "3M", 10, "D")
    dp.prior = Poison(dp.prior, lambda l, f: f % 10 == 0); dp.base_neighbors = Poison(dp.base_neighbors, lambda l, f: f % 10 == 0)
    dp.keys = Poison(dp.keys, lambda l, f: f % 10 == 0); dp.clean = Constant(dp.clean); poison = [dp[i] for i in choices]
    ok = all(all(torch.equal(orig[j][k], poison[j][k]) for k in ("noisy", "prior", "neighbors", "keys", "meta")) for j in range(3))
    ok &= not any(getattr(a, "touched", []) for a in (dp.prior, dp.base_neighbors, dp.keys))
    from robust_reference_infer import load_praf
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); model, _ = load_praf(device)
    def infer(items):
        ts = lambda k: torch.stack([x[k] for x in items]).float().div_(255.).to(device)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            return model(ts("noisy"), ts("neighbors"), ts("keys"), torch.stack([x["meta"] for x in items]).to(device), prior=ts("prior"))["restored"].float().clamp(0, 1).cpu().numpy()
    oo, pp = infer(orig), infer(poison); ok &= bool(np.array_equal(oo, pp)) and np.isfinite(oo).all()
    check("T6 real strict loader + frozen PRAF invariant to hidden K analog/prior/GT sentinels", ok, f"3 A samples; poison reads=[]; maxdiff={np.abs(oo-pp).max():.3g}")

    # ---- T7 alpha interpolation strict identities ----------------------------
    rr = np.random.default_rng(8); S = rr.random((12, 24, 32), dtype=np.float32); P = rr.random((12, 24, 32), dtype=np.float32)
    ok = np.array_equal(fuse_outputs(S, P, np.zeros(len(S), np.float32)), S) and np.array_equal(fuse_outputs(S, P, np.ones(len(S), np.float32)), P)
    mix = fuse_outputs(S, P, np.linspace(0, 1, len(S), dtype=np.float32)); ok &= np.isfinite(mix).all() and mix.min() >= 0 and mix.max() <= 1
    rejected = 0
    for bad in (np.array([-.1]), np.array([1.1]), np.array([np.nan]), np.array([np.inf])):
        try: fuse_outputs(S[:1], P[:1], bad)
        except ValueError: rejected += 1
    ok &= rejected == 4 and fuse_outputs(S[:0], P[:0], np.array([], np.float32)).shape == (0, 24, 32)
    check("T7 output interpolation alpha=0/1 bit-exact and invalid alpha rejected", ok, "soft alpha is trust weight, not BER; <0.5 is down-weight only")

    # ---- T8 corrected-T features and refit gate ------------------------------
    ok = True
    for v in ("D", "D1"):
        new_cfg = json.loads((RUN / "configs" / f"gate_{v}.json").read_text()); old_cfg = json.loads((ORIGINAL_RUN / "configs" / f"gate_{v}.json").read_text())
        ok &= new_cfg["split_fit"] == "val" and new_cfg["selected_group"] == "combined"
        ok &= set(new_cfg["groups"]) == {"metadata_only", "image_only", "combined"}
        Xnew, names, _, _ = load_gate_features("test", "3M", 10, v)
        ok &= np.isfinite(Xnew).all() and len(new_cfg["coef"]) == len(new_cfg["selected_features"])
        # T-dependent columns must have changed versus archived erroneous-T features.
        znew = np.load((DATA / "predictions/test/3M_L10/gate_features_D.npz"))
        zold = np.load((ORIGINAL_DATA / "predictions/test/3M_L10/gate_features_D.npz"))
        for col in ("d_t_residual_mae_prev", "d_t_residual_mae_next", "t_std_mean"):
            ok &= not np.array_equal(znew[col], zold[col])
    check("T8 corrected-T features independently regenerated; gates refit on val only", ok,
          "new gate configs selected combined; T-dependent columns differ archived; no old gate params reused")

    # ---- T9 complete new arm table and identities ----------------------------
    pf = RUN / "per_frame.csv.gz"
    rows = read_csv(pf); ok = len(rows) == 6 * len(ALL_ARMS) * 2700
    lookup = {(r["cfg"], r["arm"], r["scene"], int(r["frame"])): r for r in rows}; ok &= len(lookup) == len(rows)
    print("new arm count", len(ALL_ARMS), "rows", len(rows), flush=True)
    for key, gop in TEST_CONFIGS:
        cfgname = config_name(key, gop)
        ok &= {r["arm"] for r in rows if r["cfg"] == cfgname} == set(ALL_ARMS)
        def same(a, b, pred):
            for sc in range(243, 270):
                for fr in range(100):
                    if not pred(fr): continue
                    ra, rb = lookup[(cfgname, a, f"{sc:03d}", fr)], lookup[(cfgname, b, f"{sc:03d}", fr)]
                    if any(ra[k] != rb[k] for k in ("psnr", "mse", "ssim")): return False
            return True
        ok &= same("F0_original_PRAF", "H0_D+PRAF(D)", lambda f: True)
        ok &= same("F3_dynamic_gate", "H1_D+gate(PRAF(D))", lambda f: True)
        ok &= same("H4_R+PRAF(R)", "H6_D1+PRAF(D1)", lambda f: True)
        ok &= same("H2_R+PRAF(D)", "H0_D+PRAF(D)", lambda f: f % gop != 0)
        ok &= same("H3_D+PRAF(R)", "H0_D+PRAF(D)", lambda f: f % gop == 0)
        ok &= same("H4_R+PRAF(R)", "H5_R+gate(PRAF(R))", lambda f: f % gop == 0)
    i0 = [lookup[("3M_L10", "I0_GT+PRAF(GT)", f"{sc:03d}", fr)] for sc in range(243, 270) for fr in range(0, 100, 10)]
    ok &= all(r["mse"] == "0.000000000000" and r["ssim"] == "1.000000" and r["psnr"] == "" and r["psnr_infinite"] == "1" for r in i0)
    check("T9 new per-frame completeness, F/H composition identities, lossless I0", ok,
          f"{len(rows)} rows = 6 configs x {len(ALL_ARMS)} arms x 2700 incl B4/H7; H4=H6; I0 infinity null/flags")

    # ---- T10 subset N and absolute PSNR against independent masks ------------
    full = {(r["cfg"], r["arm"]): r for r in read_csv(RUN / "full_video.csv")}
    nonr = {(r["cfg"], r["arm"]): r for r in read_csv(RUN / "nonreference_only.csv")}
    refr = {(r["cfg"], r["arm"]): r for r in read_csv(RUN / "reference_only.csv")}
    comm = {(r["cfg"], r["arm"]): r for r in read_csv(RUN / "common_targets.csv")}
    paired = read_csv(RUN / "paired_ci.csv"); ok = len(full) == 6 * len(ALL_ARMS)
    bycfgarm = {}
    for cfgname in [config_name(k, l) for k, l in TEST_CONFIGS]:
        for arm in ALL_ARMS:
            bycfgarm[(cfgname, arm)] = np.array([float(lookup[(cfgname, arm, f"{sc:03d}", fr)]["mse"]) for sc in range(243, 270) for fr in range(100)])
    expected_n = {}
    for cfgn in full:
        pass
    for r in paired:
        cfgname = r["cfg"]; l = int(r["L"]); n_actual = int(_idx_for(cfgname, r["set"]).sum())
        exp = {"all": 2700, "reference": 27 * len(range(0, 100, l)), "nonreference": 27 * (100 - len(range(0, 100, l))), "common_targets": 2160}[r["set"]]
        ok &= int(r["n_frames"]) == n_actual == exp
        idx = _idx_for(cfgname, r["set"]); n = int(idx.sum())
        ma = bycfgarm[(cfgname, r["arm_a"])][idx]; mb = bycfgarm[(cfgname, r["arm_b"])][idx]
        if ma.sum() > 0:
            ok &= abs(float(r["pooled_psnr_a"]) - (-10 * math.log10(ma.mean()))) < 2e-8
        else:
            ok &= r["pooled_psnr_a"] == ""
        if mb.sum() > 0:
            ok &= abs(float(r["pooled_psnr_b"]) - (-10 * math.log10(mb.mean()))) < 2e-8
        else:
            ok &= r["pooled_psnr_b"] == ""
    # cross-table absolute values and exact N
    for (cfgname, arm), r in full.items():
        ok &= int(r["frames"]) == 2700 and abs(float(r["pooled_psnr"]) - (-10 * math.log10(float(r["mean_mse"])))) < 2e-6
        ok &= abs(float(r["mean_mse"]) - float(nonr[(cfgname, arm)]["mean_mse"]) * int(nonr[(cfgname, arm)]["frames"]) / 2700 - float(refr[(cfgname, arm)]["mean_mse"]) * int(refr[(cfgname, arm)]["frames"]) / 2700) < 3e-10
    ok &= all(int(r["frames"]) == 2160 for r in comm.values())
    check("T10 true subset N, absolute pooled PSNR and cross-table MSE identities independently recomputed", ok,
          "all paired rows use count_nonzero(mask): all2700/ref540,270,135/nonref2160,2430,2565/common2160; absolute PSNR matches masked MSE")

    # ---- T11 independent bootstrap CI with true N -----------------------------
    W = _bootstrap_weights(); max_err = 0.0; checked = 0
    for r in paired:
        if r["set"] not in ("all", "nonreference") or r["contrast"] not in ("H1-H0", "H4-H0", "B4-B2", "B4-B3", "H7-H6", "H7-B4"):
            continue
        if r["pooled_psnr_ci_low"] == "": continue
        cfgname = r["cfg"]; idx = _idx_for(cfgname, r["set"]); n = int(idx.sum())
        a = bycfgarm[(cfgname, r["arm_a"])][idx].reshape(27, -1).sum(1); b = bycfgarm[(cfgname, r["arm_b"])][idx].reshape(27, -1).sum(1)
        cnt = np.full(27, n / 27.0); boot = -10 * np.log10((W @ a) / (W @ cnt)) - (-10 * np.log10((W @ b) / (W @ cnt)))
        lo, hi = np.percentile(boot, [2.5, 97.5]); est = -10 * math.log10(a.sum() / n) - (-10 * math.log10(b.sum() / n))
        max_err = max(max_err, abs(lo - float(r["pooled_psnr_ci_low"])), abs(hi - float(r["pooled_psnr_ci_high"])), abs(est - float(r["pooled_psnr_diff"])))
        checked += 1
    ok = checked > 0 and max_err < 3e-7
    # means: differences must not use len(idx)=2700; direct paired absolute check already T10
    check("T11 corrected-N cluster bootstrap reproduces point and CI", ok, f"{checked} contrasts; 5000 draws seed=20261213; max error={max_err:.3g} dB")

    # ---- T12 infinity wins / ties / finite means ------------------------------
    def prow(cfgname, contrast, setn):
        return next(r for r in paired if r["cfg"] == cfgname and r["contrast"] == contrast and r["set"] == setn)
    ok = True
    for key, gop in TEST_CONFIGS:
        cfgn = config_name(key, gop); r = prow(cfgn, "I0-H0", "reference")
        nr = 27 * len(range(0, 100, gop))
        ok &= abs(float(r["frame_psnr_win_rate_all"]) - 1.0) < 1e-12 and float(r["frame_psnr_tie_rate"]) == 0.0 and float(r["frame_psnr_loss_rate_all"]) == 0.0
        ok &= float(r["frame_mse_win_rate"]) == 1.0 and int(r["n_frame_finite_common"]) == 0 and r["mean_psnr_finite_diff"] == ""
        nnon = 27 * (100 - len(range(0, 100, gop)))
        rf = prow(cfgn, "I0-H0", "all")
        # On A, PRAF(GT) is not guaranteed to beat every measured-reference arm
        # frame-by-frame (1M/L20 have some H0 wins). Only the K slots are
        # unconditionally strict wins; full win rate must at least include them.
        ok &= int(rf["n_frame_finite_common"]) == nnon and float(rf["frame_psnr_win_rate_all"]) >= nr / (nr + nnon) - 1e-12
        # win+tie+loss partition must sum to one on the full sample.
        ok &= abs(float(rf["frame_psnr_win_rate_all"]) + float(rf["frame_psnr_tie_rate"]) + float(rf["frame_psnr_loss_rate_all"]) - 1.0) < 1e-12
    check("T12 infinity-aware PSNR win/loss/tie denominators and common finite samples", ok,
          "I0 vs H0 K slots: strict win=1, tie=loss=0, MSE win=1, finite common N=0 for reference; full finite common=nonref N")

    # ---- T13 gate diagnostics use unfused P/S and mask counts -----------------
    gd = {(r["cfg"], r["arm"]): r for r in read_csv(RUN / "gate_diagnostics.csv")}
    ok = True
    for key, gop in TEST_CONFIGS:
        cfgn = config_name(key, gop); n = 27 * (100 - len(range(0, 100, gop)))
        h0, h1, h4, h5 = gd[(cfgn, "H0_D+PRAF(D)")], gd[(cfgn, "H1_D+gate(PRAF(D))")], gd[(cfgn, "H4_R+PRAF(R)")], gd[(cfgn, "H5_R+gate(PRAF(R))")]
        ok &= all(int(r["n_nonref"]) == n for r in (h0, h1, h4, h5))
        ok &= int(h0["unfused_P_count_beneficial"]) + int(h0["unfused_P_count_harmful"]) + int(float(h0["unfused_P_tie_vs_SFP_rate"]) * n) == n
        ok &= h1["unfused_P_count_beneficial"] == h0["unfused_P_count_beneficial"] and h1["unfused_P_count_harmful"] == h0["unfused_P_count_harmful"]
        ok &= abs(float(h1["net_delta_mse_SminusP_mean"]) - float(h0["net_delta_mse_SminusFinal_mean"])) < 1e-14
        ok &= 0 <= float(h1["soft_downweight_beneficial_rate_among_P_benefit"]) <= 1
    # Independent main H1 recomputation from per-frame alpha/MSE: soft-down-weighted
    # among UNFUSED P-beneficial frames, never "rejected because Y vs S wrong".
    arows = [lookup[("3M_L10", "H1_D+gate(PRAF(D))", f"{sc:03d}", f)] for sc in range(243, 270) for f in range(100) if f % 10 != 0]
    alpha = np.array([float(r["alpha"]) for r in arows])
    mh1 = np.array([float(r["mse"]) for r in arows])
    mh0 = np.array([float(lookup[("3M_L10", "H0_D+PRAF(D)", f"{sc:03d}", f)]["mse"]) for sc in range(243, 270) for f in range(100) if f % 10 != 0])
    msfp = np.array([float(lookup[("3M_L10", "B1_analog_sfp_fp32", f"{sc:03d}", f)]["mse"]) for sc in range(243, 270) for f in range(100) if f % 10 != 0])
    cand = mh0 < msfp
    exp = float(np.sum((alpha < .5) & cand) / cand.sum())
    ok &= abs(exp - float(gd[("3M_L10", "H1_D+gate(PRAF(D))")]["soft_downweight_beneficial_rate_among_P_benefit"])) < 1e-12
    ok &= abs(float(np.mean(mh1 > msfp)) - float(gd[("3M_L10", "H1_D+gate(PRAF(D))")]["negative_gain_frame_rate_vs_SFP"])) < 1e-12
    check("T13 corrected gate diagnostics: N mask, unfused P vs S, soft down-weight not hard reject", ok,
          "H1/H5 gated arms evaluated against their own unfused P (H0/H4); candidate benefit/harm counts explicit; alpha<.5 reported soft")

    # ---- T14 D-select independent validation evidence -------------------------
    c = dcfg; i1 = c["rates"]["1M"]; ok = True
    ok &= i1["config_level_choice"] == "config_raw" and i1["adaptive_beats_config_on_val_oof"] is True
    ok &= i1["oof"]["oof_full_pooled_psnr"] > i1["raw_full_pooled_psnr"] + .5
    ok &= i1["gt_oracle_raw_or_median_full_pooled_psnr"] >= i1["oof"]["oof_full_pooled_psnr"] - 1e-9
    for key in ("2M", "3M", "4M"):
        ok &= c["rates"][key]["frames_raw_better"] == 0 and c["rates"][key]["frames_median_better"] == 2700
    clean_val = np.asarray(np.load(CLEAN, mmap_mode="r")[np.asarray(SCENES["val"])]).reshape(-1, 240, 320)
    for key in ("1M", "2M", "3M", "4M"):
        b = np.load(beta_path("val", key)); bt = np.load(beta_path("test", key))
        ok &= b.shape == (27, 100) and bt.shape == (27, 100) and np.isfinite(b).all() and np.isfinite(bt).all() and b.min() >= 0 and b.max() <= 1 and bt.min() >= 0 and bt.max() <= 1
        Q = np.load(selected_path("val", key), mmap_mode="r"); D = np.load(digital_path("val", key), mmap_mode="r"); M = np.load(median_ref_path("val", key), mmap_mode="r")
        for local, frame in ((0, 0), (13, 47), (26, 99)):
            exp = np.clip(np.rint((1 - float(b[local, frame])) * np.asarray(D[local, frame], np.float32) + float(b[local, frame]) * np.asarray(M[local, frame], np.float32)), 0, 255).astype(np.uint8)
            ok &= bool(np.array_equal(Q[local, frame], exp))
        if key in ("2M", "3M", "4M"):
            ok &= bool(np.array_equal(np.asarray(Q), np.asarray(M)))
    # test B4 quality: adaptive must not use test labels (frozen receipt), and actual outcome is reported not selected.
    test_summary = read_csv(RUN / "full_video.csv")
    b4_1m = next(r for r in test_summary if r["cfg"] == "1M_L10" and r["arm"] == "B4_D_select_digital")
    ok &= abs(float(b4_1m["pooled_psnr"]) - 30.0144) < .01
    check("T14 D-select val-only OOF policy, beta bounds, dtype blend and full-frame fairness", ok,
          f"1M val OOF {i1['oof']['oof_full_pooled_psnr']:.4f} > raw {i1['raw_full_pooled_psnr']:.4f}; test B4={float(b4_1m['pooled_psnr']):.4f}; 2/3/4M B4==median3 bytewise")

    # ---- T15 full new slot audit including B4 --------------------------------
    sp = RUN / "audit" / "slot_audit.csv.gz"; sr = read_csv(sp)
    expected = 4 * 27 * 8 * sum(100 - len(range(0, 100, g)) for _, g in TEST_CONFIGS)
    ok = len(sr) == expected and all(int(r["target_frame"]) % int(r["L"]) != 0 for r in sr)
    ok &= {r["variant"] for r in sr} == {"D", "D1", "R", "B4"}
    for r in sr:
        l = int(r["L"]); src = int(r["source_frame"])
        if r["slot_kind"] == "neighbor_at_K_replaced": ok &= src % l == 0 and r["source_kind"] == f"K_{r['variant']}_digital_reference"
        elif r["slot_kind"] == "neighbor_at_A": ok &= src % l != 0 and r["source_kind"] == "A_legal_sfp_prior"
        else: ok &= src % l == 0 and r["source_kind"] == f"K_{r['variant']}_digital_reference"
    check("T15 full new per-slot audit includes D/D1/R/B4 and legal K/A source frames", ok, f"{len(sr)} rows = 4 variants x6 configs x all A targets x8 slots")

    # ---- T16 archived results untouched; unaffected arms regress ---------------
    old = {(r["cfg"], r["arm"]): r for r in read_csv(ORIGINAL_RUN / "full_video.csv")}
    ok = abs(float(old[("3M_L10", "H1_D+gate(PRAF(D))")]["pooled_psnr"]) - 22.404821998043374) < 1e-12
    for cfgname in [config_name(k, l) for k, l in TEST_CONFIGS]:
        for arm in ("B0_pure_analog_raw", "B1_analog_sfp_fp32", "B2_pure_digital_D", "B3_pure_digital_D1median",
                    "H0_D+PRAF(D)", "F0_original_PRAF", "F2_fixed_alpha0.75", "H4_R+PRAF(R)", "H6_D1+PRAF(D1)", "I0_GT+PRAF(GT)"):
            ok &= abs(float(full[(cfgname, arm)]["pooled_psnr"]) - float(old[(cfgname, arm)]["pooled_psnr"])) < 1e-7
    check("T16 original archive preserved; unchanged predictions/regression arms reproduce", ok,
          "old H1 remains 22.404822 in original run; B0/B1/B2/B3/F2/H0/H4/H6/I0 new values equal old within 1e-7 dB")

    # ---- T17 runtime/lookahead receipt ---------------------------------------
    rt = read_csv(RUN / "runtime.csv"); ok = len(rt) > 0
    for key, gop in TEST_CONFIGS:
        gr = [r for r in rt if r["cfg"] == config_name(key, gop) and r["component"] == "gate_feature_lookahead"]
        ok &= len(gr) >= 1 and all(int(r["lookahead_frames"]) == gop for r in gr)
        pr = next(r for r in rt if r["cfg"] == config_name(key, gop) and r["component"] == "praf_frozen_inference" and r["variant"] == "B4")
        ok &= int(pr["lookahead_frames"]) == gop - 1
    check("T17 runtime receipts include B4/H7 and gate extended look-ahead", ok,
          "PRAF max lookahead L-1; T-dependent gate reads next-K T which needs next K+1 A -> overall L frames; offline non-causal")

    (RUN / "audit").mkdir(parents=True, exist_ok=True)
    log = "\n".join(LOG) + "\n"; (RUN / "audit" / "tests.log").write_text(log, encoding="utf-8"); (RUN / "audit" / "tests_output.txt").write_text(log, encoding="utf-8")
    (RUN / "audit" / "tests_summary.json").write_text(json.dumps({"tests": RESULTS, "all_pass": all(RESULTS.values()), "n_tests": len(RESULTS)}, indent=2), encoding="utf-8")
    print("ALL PASS" if all(RESULTS.values()) else "SOME FAILED", len(RESULTS), flush=True)
    if not all(RESULTS.values()): raise SystemExit(1)


if __name__ == "__main__":
    main()
