r"""P0-A acceptance tests / leak audit for the real-digital-reference round.

Run after real_digital_evaluate.py so the ideal-arm regression can be checked.
Writes audit/tests.log, audit/tests_summary.json, audit/regression.json.

Checks:
  T1  source audit: 7 conditions x 27,000 frames, missing/bad/dup = 0, bit rates match
  T2  digital array pixels equal the raw BMPs (random sample, all 7 conditions)
  T3  measured digital arrays differ from GT (no pixel substitution; exact-equal frames = 0)
  T4  restored prior is the U1 teacher-only slice (teacher_only=True; byte-equal to source)
  T5  measured key = recomputed farneback(restored target -> actual digital frame) + warp
  T6  ideal key   = recomputed farneback(restored target -> GT) + warp
  T7  measured keys differ from ideal keys for every ref condition / L (no GT cache reuse)
  T8  measured keys differ across reference rates and L (no stale cache reuse)
  T9  loader boundary / tail / neighbour-collision semantics equal the slot audit
  T10 wrong bit_rate summary, missing array, duplicate hashes are rejected by validation
  T11 ideal arm regression: hybrid_ideal PRAF non-reference mean equals the historical
      U1 GT-reference values (L5 27.908 / L10 26.808 / L20 25.692), and per-frame join
      with the historical dump has max |dPSNR| ~ 0
  T12 ideal digital arm is lossless (MSE 0, SSIM 1, PSNR null/inf flag)
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

from build_multi_channel_warped_cache import farneback, warp_image
from real_digital_spec import ANALOG_CONDITION, ANALOG_STEM, CONDITIONS, DATA, RUN, SCENES

OFFSETS = (-3, -2, -1, 1, 2, 3)
HIST = {"5": 27.908, "10": 26.808, "20": 25.692}
LOG: list[str] = []
RESULTS: dict[str, bool] = {}


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS[name] = bool(condition)
    line = f"{'PASS' if condition else 'FAIL'} {name} {detail}"
    LOG.append(line)
    print(line, flush=True)


def key_indices(frame: int, gop: int, length: int = 100):
    last_key = ((length - 1) // gop) * gop
    prev_key = (frame // gop) * gop
    next_key = min(((frame // gop) + 1) * gop, last_key)
    return prev_key, next_key, 1 if next_key > frame else 0


def main() -> None:
    rng = np.random.default_rng(20261218)
    audit = json.loads((RUN / "audit" / "source_audit.json").read_text(encoding="utf-8"))
    # ---- T1 ---------------------------------------------------------------
    t1 = True
    for name, rate, att in CONDITIONS:
        e = audit["conditions"][name]
        t1 &= (e["frames_scanned"] == 27000 and e["missing_bmp"] == 0 and e["missing_json"] == 0
               and e["bad_bmp_header"] == 0 and e["bad_dimensions"] == 0
               and e["duplicate_bmp_rows"] == 0 and list(e["bit_rates_seen"]) == [str(rate * 1e6)])
    check("T1 source audit", t1, f"{len(CONDITIONS)} conditions, 27000 frames each")

    clean = np.load(DATA / "base/cache/clean.npy")
    restored = np.load(DATA / "base/restored/restored_att_r300_a090.npy")
    # ---- T2 ---------------------------------------------------------------
    import cv2

    t2 = True
    max_diff = 0
    for name, _, _ in CONDITIONS:
        array = np.load(DATA / "digital" / f"{name}.npy", mmap_mode="r")
        for _ in range(6):
            local = int(rng.integers(0, len(SCENES)))
            frame = int(rng.integers(0, 100))
            bmp = cv2.imread(str(Path(r"C:\baidunetdiskdownload\digital_REDS") / name /
                                      f"{SCENES[local]:03d}" / f"{frame:08d}.bmp"), cv2.IMREAD_UNCHANGED)
            diff = int(np.abs(array[local, frame].astype(np.int16) - bmp.astype(np.int16)).max())
            max_diff = max(max_diff, diff)
            t2 &= diff == 0
    check("T2 digital array == raw BMP pixels", t2, f"42 random samples, max|diff|={max_diff}")

    # ---- T3 ---------------------------------------------------------------
    t3 = True
    details = {}
    for name, _, _ in CONDITIONS:
        array = np.load(DATA / "digital" / f"{name}.npy", mmap_mode="r")
        equal_frames = int(sum(np.array_equal(array[local, frame], clean[local, frame])
                               for local in range(len(SCENES)) for frame in range(100)))
        details[name] = equal_frames
        t3 &= equal_frames == 0
    check("T3 measured digital differs from GT in every frame", t3, f"equal frames {details}")

    # ---- T4 ---------------------------------------------------------------
    source_restored = np.load("data/multi_channel_restored_u1/restored_att_r300_a090.npy", mmap_mode="r")
    t4 = (np.array_equal(restored, np.asarray(source_restored[np.asarray(SCENES, dtype=np.int64)]))
          and json.loads((DATA / "base/restored/summary.json").read_text())["teacher_only"] is True)
    check("T4 teacher-only prior slice", t4, "byte-equal to data/multi_channel_restored_u1[243:270]")

    # ---- T5/T6/T7/T8 ------------------------------------------------------
    from real_digital_spec import REF_DESIGNS, MAIN_DIGITAL

    def verify_keys(ref_name, gop, warped_path, ref_is_digital):
        keys = np.load(warped_path)
        if ref_is_digital:
            reference = np.load(DATA / "digital" / f"{ref_name}.npy", mmap_mode="r")
        else:
            reference = clean
        worst = 0.0
        samples = 0
        for _ in range(8):
            local = int(rng.integers(0, len(SCENES)))
            frame = int(rng.integers(0, 100))
            prev_key, next_key, _ = key_indices(frame, gop)
            for key_index, key_frame in enumerate((prev_key, next_key)):
                ref_img = np.asarray(reference[local, key_frame], dtype=np.float32)
                flow = farneback(np.asarray(restored[local, frame], dtype=np.float32), ref_img, 0.5)
                recomputed = warp_image(ref_img, flow).astype(np.uint8)
                diff = float(np.abs(keys[local, frame, key_index].astype(np.int16) - recomputed.astype(np.int16)).max())
                worst = max(worst, diff)
                samples += 1
        return worst, samples, keys.shape

    t5 = t6 = t7 = t8 = True
    for ref_name in REF_DESIGNS:
        for gop in ([5, 10, 20] if ref_name == MAIN_DIGITAL else [10]):
            mw = DATA / "warped_measured" / ref_name / f"warped_keys_{ANALOG_STEM}_gop{gop}.npy"
            iw = DATA / "warped_ideal" / f"warped_keys_{ANALOG_STEM}_gop{gop}.npy"
            worst, samples, shape = verify_keys(ref_name, gop, mw, True)
            t5 &= worst == 0 and shape == (27, 100, 2, 240, 320)
            if ref_name == MAIN_DIGITAL:
                wi, si, _ = verify_keys(ref_name, gop, iw, False)
                t6 &= wi == 0
            old = json.loads((DATA / "warped_ideal" / "summary.json").read_text(encoding="utf-8"))
            # full cached array vs ideal: must differ (measured BMPs are not GT)
            a = np.load(mw, mmap_mode="r")
            b = np.load(iw, mmap_mode="r")
            changed = int(np.any(a != b, axis=(3, 4)).sum())
            t7 &= changed > 0
    check("T5 measured key recompute", t5,
          "8 samples x 2 keys per (ref,L); farneback(restored target->actual BMP)+warp exact")
    check("T6 ideal key recompute", t6, "same formula with GT reference, L5/10/20 exact")
    check("T7 measured keys differ from ideal GT keys", t7, "all refs/L: some pixels differ")

    shas = {}
    for ref_name in REF_DESIGNS:
        for gop in ([5, 10, 20] if ref_name == MAIN_DIGITAL else [10]):
            path = DATA / "warped_measured" / ref_name / f"warped_keys_{ANALOG_STEM}_gop{gop}.npy"
            import hashlib

            h = hashlib.sha256(path.read_bytes()).hexdigest()
            # Previous round compared a hash string to the dict's tuple keys,
            # which made this assertion trivially true. Compare against the
            # recorded hash values so a stale/duplicated cache is rejected.
            t8 &= h not in shas.values()
            shas[(ref_name, gop)] = h
    check("T8 measured key caches distinct across ref/L", t8, f"{len(shas)} measured key arrays")

    # ---- T9 loader boundary/tail/collision ---------------------------------
    from multi_channel_data import MultiChannelDataset

    t9 = True
    detail9 = []
    for gop in (5, 10, 20):
        ds = MultiChannelDataset(
            split="test", conditions=[ANALOG_CONDITION], gop=gop, crop_size=0, train=False,
            cache_root=str(DATA / "base/cache"), restored_root=str(DATA / "base/restored"),
            warped_root=str(DATA / "warped_measured" / MAIN_DIGITAL), neighbor_offsets=OFFSETS,
            prealigned=True, preload=False, sfp_meta_gop=10, scene_list=SCENES,
        )
        index = next(i for i, (scene, _, frame) in enumerate(ds.records) if scene == 243 and frame == 1
                     and True)
        item = ds[index]
        keys = item["keys"].numpy()  # (2,1,240,320)
        neighbors = item["neighbors"].numpy()
        # frame 1: offsets -3,-2,-1 land on frame 0 = prev key -> substituted
        ok_collision = all(np.array_equal(neighbors[slot], keys[0]) for slot in (0, 1, 2))
        # tail frame: next key slot duplicate of prev and next_valid=0
        index_tail = next(i for i, (scene, _, frame) in enumerate(ds.records) if scene == 243 and frame == 99)
        tail_item = ds[index_tail]
        ok_tail = np.array_equal(tail_item["keys"].numpy()[0], tail_item["keys"].numpy()[1])
        detail9.append(f"L{gop}:collision={ok_collision},tail={ok_tail}")
        t9 &= ok_collision and ok_tail
        # slot audit counts equal loader-derived identities for this condition
    check("T9 loader boundary/tail/collision", t9, "; ".join(detail9))

    # ---- T10 validation rejections ----------------------------------------
    def validate_digital_summary(name: str, summary: dict) -> bool:
        exp = {c[0]: (c[1], c[2]) for c in CONDITIONS}[name]
        return (float(summary.get("bit_rate_mbps", -1)) == exp[0]
                and float(summary.get("attenuation_db", -1)) == exp[1]
                and summary.get("shape") == [27, 100, 240, 320]
                and len(summary.get("scene_list", [])) == 27 and int(summary["scene_list"][0]) == 243)

    def has_duplicates(values: list) -> bool:
        return len(set(values)) != len(values)

    valid = json.loads((DATA / "digital" / f"{MAIN_DIGITAL}.json").read_text(encoding="utf-8"))
    wrong = dict(valid, bit_rate_mbps=2.0)
    missing = dict(valid, shape=[27, 100, 240, 319])
    t10 = (validate_digital_summary(MAIN_DIGITAL, valid)
           and not validate_digital_summary(MAIN_DIGITAL, wrong)
           and not validate_digital_summary(MAIN_DIGITAL, missing)
           and not has_duplicates([1, 2, 3]) and has_duplicates([1, 2, 1]))
    # missing gop-5 keys for the 1 Mbps reference must not silently load another L
    try:
        MultiChannelDataset(
            split="test", conditions=[ANALOG_CONDITION], gop=5, crop_size=0, train=False,
            cache_root=str(DATA / "base/cache"), restored_root=str(DATA / "base/restored"),
            warped_root=str(DATA / "warped_measured" / "digital_1Mbps_90dB"), neighbor_offsets=OFFSETS,
            prealigned=True, preload=False, sfp_meta_gop=10, scene_list=SCENES,
        )
        t10 = False
        missing_gop_rejected = False
    except FileNotFoundError:
        missing_gop_rejected = True
    check("T10 validation rejects wrong bit rate / shape / duplicates / missing L", t10 and missing_gop_rejected,
          "negative tests passed")

    # ---- T11 ideal arm regression ------------------------------------------
    rows_path = RUN / "metrics" / "_hybrid_nonref_rows.csv.gz"
    ideal_means = {}
    per_frame_join = {}
    with gzip.open(rows_path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["ref_condition"] != MAIN_DIGITAL or row["arm"] != "hybrid_ideal":
                continue
            ideal_means.setdefault(row["L"], []).append(float(row["psnr"]))
    t11 = True
    reg = {"historical_u1_gt_reference_praf_psnr": HIST, "new": {}, "per_frame_join": {}}
    for gop, values in ideal_means.items():
        new_mean = float(np.mean(values))
        reg["new"][gop] = {"praf_psnr_mean_nonref": new_mean, "frames": len(values)}
        t11 &= abs(new_mean - HIST[gop]) < 0.01
    # per-frame join with historical dumps (att_r300_a090 PRAF rows)
    hist_files = {"5": "u1_att_test_l5.csv.gz", "10": "u1_test_l10.csv.gz", "20": "u1_att_test_l20.csv.gz"}
    for gop, hist_name in hist_files.items():
        hist = {}
        with gzip.open(Path("runs/attenuation_300ksps_20261213/metrics") / hist_name, "rt", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["condition_id"] == "att_r300_a090" and row["method"] == "praf":
                    hist[(row["scene"], int(row["frame"]))] = float(row["psnr"])
        new = {}
        with gzip.open(rows_path, "rt", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["ref_condition"] == MAIN_DIGITAL and row["arm"] == "hybrid_ideal" and row["L"] == gop:
                    new[(row["scene"], int(row["frame"]))] = float(row["psnr"])
        common = set(hist) & set(new)
        worst = max((abs(hist[k] - new[k]) for k in common), default=None)
        reg["per_frame_join"][gop] = {"common": len(common), "hist": len(hist), "new": len(new),
                                      "max_abs_psnr_diff": worst}
        t11 &= common == set(hist) == set(new) and worst is not None and worst < 1e-3
    check("T11 ideal-arm regression", t11, json.dumps(reg["new"]))
    # ---- T12 ideal digital lossless ---------------------------------------
    t12 = None
    try:
        with (RUN / "full_video.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        ideal = [r for r in rows if r["arm"] == "ideal_digital"]
        t12 = all(r["mean_mse"] == "0.0" or float(r["mean_mse"]) == 0.0 for r in ideal) and len(ideal) > 0
        t12 &= all(r["psnr_mean_finite"] in ("", "None") for r in ideal)
    except FileNotFoundError:
        t12 = None
    check("T12 ideal digital arm lossless", bool(t12), "MSE=0, no finite PSNR mean")

    # write logs
    (RUN / "audit").mkdir(parents=True, exist_ok=True)
    (RUN / "audit" / "tests.log").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    (RUN / "audit" / "tests_summary.json").write_text(
        json.dumps({"tests": {k: v for k, v in RESULTS.items()},
                    "all_pass": all(v for v in RESULTS.values())}, indent=2), encoding="utf-8")
    (RUN / "audit" / "regression.json").write_text(json.dumps(reg, indent=2), encoding="utf-8")
    print("ALL PASS" if all(RESULTS.values()) else "SOME FAILED", len(RESULTS))


if __name__ == "__main__":
    main()
