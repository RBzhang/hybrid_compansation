# 2026-12-18 real-digital-reference round — executed commands

Interpreter: `C:\Users\ZY\.conda\envs\kun\python.exe` (here `$py`). Working directory: repository root.
Raw data (read-only): `C:\baidunetdiskdownload\digital_REDS\digital_*`; GT `C:\baidunetdiskdownload\receivedImage\GT_320x240`.
New caches: `data/real_digital_reference_20261218/` (ignored by git; summaries/hashes in audit/).

```powershell
# P0-A: source audit, corrected test metrics, all-270 verification
& $py real_digital_audit.py                # all 7 conditions x 27,000 frames: headers, JSON, sha256 -> source_manifest.csv.gz
& $py real_digital_fix_metrics.py          # corrected PSNR/bitdiff formulas for audit/source_metrics_test.csv
& $py real_digital_audit_all270.py         # 270-scene PSNR/SSIM7 cross-check vs upstream table

# P0-A: isolated caches (digital arrays, test-scene slices, ideal GT cache, measured-reference keys)
& $py real_digital_build_caches.py --stage digital base ideal measured
& $py real_digital_audit_slots.py           # slot_audit.csv.gz (measured + ideal, L5/10/20)
& $py real_digital_manifest.py              # audit/asset_hashes.json

# P0-B: six-arm evaluation (frozen U1 weights; 27 test scenes x 100 frames)
& $py real_digital_evaluate.py              # main 3Mbps/90 L5,10,20 + 1/2/4 Mbps/90 at L10 (~17 min)
& $py real_digital_fix_sfp.py               # corrected analog_sfp metric target (see audit/sfp_allframes_fix.json)
& $py real_digital_reports.py               # per_frame/per_scene/per_condition/full_video/common_targets/paired_ci
& $py real_digital_strata.py                # reference-quality / row-sync strata
& $py real_digital_tests.py                 # 12 acceptance tests -> audit/tests.log, regression.json
& $py real_digital_figures.py               # F-RD1..F-RD5 + qualitative manifest

# P0-B output tables in runs/real_digital_reference_20261218/: per_frame.csv.gz, per_scene.csv,
# per_condition.csv, full_video.csv, common_targets.csv, paired_ci.csv, figure_index.csv.
```

## Data identity (short)

- 7 conditions × 270 scenes × 100 frames = 189,000 BMP+JSON pairs; all shapes 320×240 uint8 8-bit BMP;
  JSON bit_rate matches the directory name; sample_rate 5×bit_rate; no missing/extra files; no duplicate
  BMP hashes; every JSON has 240 row entries, crc_present=false, filled_rows=240; row-sync abnormal /
  predicted rows statistics equal the upstream table (e.g. 3 Mbps/90: 11.281%, 4 Mbps/90: 74.474%).
- Test scenes 243–269 metrics use the 7×7 valid-window SSIM (upstream definition); all-270 cross-check
  is in `audit/source_metrics_all270.csv`.

## Weights (frozen; SHA-256 in audit/asset_hashes.json)

- U1 SFP: `runs/attenuation_300ksps_20261213/u1_sfp_24k/best.pt` (raw 24k, SHA-256 7cab8f1f…)
- U1 PRAF: `runs/attenuation_300ksps_20261213/u1_praf_ssim/best_ema.pt` (EMA 52k, SHA-256 in asset_hashes.json)

## Metric definitions (all arms same code)

- Per-frame PSNR = 10·log10(1/MSE) with MSE on [0,1] normalized images; reported as per-frame mean
  ("PSNR mean") **and** pooled PSNR = 10·log10(1 / mean MSE over frames).
- SSIM = project implementation (`losses.ssim_per_sample`: 11-pixel Gaussian, σ1.5, data range [0,1]).
  The upstream 7×7 valid-window SSIM is used only for the source audit; we state the difference.
- Q25 = PSNR≥25 and SSIM≥0.90; Q30 = PSNR≥30 and SSIM≥0.95 (joint, per frame).
- GT is lossless: MSE=0, SSIM=1, PSNR=∞ → JSON null / CSV empty; never averaged as a finite number
  (we report `psnr_mean_finite` over finite frames plus the count of infinite frames).
- Hybrid (measured ref): reference slots = real measured digital BMP; non-reference = U1 PRAF with keys
  warped from the measured BMPs; Hybrid (ideal ref): reference slots = GT; non-reference = U1 PRAF with
  the rebuilt GT-key cache. Ideal Digital = GT at every slot.
