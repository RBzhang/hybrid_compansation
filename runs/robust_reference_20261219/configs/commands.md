# 2026-12-19 robust-reference round — executed commands

Repository: `C:\baidunetdiskdownload\kfm_restore_baseline`, branch `feat/analog-v3`.
Python: `C:\Users\ZY\.conda\envs\kun\python.exe` (torch 2.11.0+cu128, CUDA RTX 5070 Ti Laptop 12 GB, OpenCV 5.0.0).
Input task commit: `2576f68952f07cc53bd9be8d2492c3373b373b84`.
Large caches: `data/robust_reference_20261219/` (ignored, not overwritten). Archived outputs: `runs/robust_reference_20261219/`.

```powershell
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'
git fetch origin --prune
git pull --ff-only

# Fresh digital/val-test slices, strict A-only SFP prior, val-only median selection.
& $py robust_reference_build.py digital --splits val test
& $py robust_reference_build.py prior --splits val test
& $py robust_reference_build.py select-median
& $py robust_reference_build.py median --splits val test

# Analog temporal key prior T_k: nearest legal A SFP neighbours only.
& $py robust_reference_build.py temporal --splits val --gops 10
& $py robust_reference_build.py temporal --splits test --gops 5 10 20

# Val-only fixed reference-restoration weight, archived in val_calibration.json.
& $py robust_reference_calibrate.py

# Restored reference R, strict base neighbours and all key warps in fresh namespace.
& $py robust_reference_build.py restored --splits val test
& $py robust_reference_build.py neighbors --splits val test --workers 6
& $py robust_reference_build.py keys --splits val --configs 3M_L10 --variants D D1 R --workers 6
& $py robust_reference_build.py keys --splits test --configs 3M_L5 3M_L10 3M_L20 1M_L10 2M_L10 4M_L10 --variants D D1 R --workers 6

# Frozen models: SFP evaluation is FP32/no autocast on clean GT; PRAF stays frozen.
& $py robust_reference_build.py sfp --splits val test

# Val predictions for D, D1 and R, then val-only ridge-gate fitting (D and D1).
& $py robust_reference_infer.py --split val --configs 3M_L10 --variants D D1 R --batch-size 4
& $py robust_reference_features.py --splits val --configs 3M_L10 --variants D D1
& $py robust_reference_gate.py --variants D D1

# S1/S2 test predictions: 6 configurations x 3 variants = 18 frozen forward passes.
& $py robust_reference_infer.py --split test --configs 3M_L5 3M_L10 3M_L20 1M_L10 2M_L10 4M_L10 --variants D D1 R --batch-size 4

# Test features and final arm assembly (no inference inside finalize).
& $py robust_reference_features.py --splits test --configs 3M_L5 3M_L10 3M_L20 1M_L10 2M_L10 4M_L10 --variants D D1
& $py robust_reference_finalize.py
& $py robust_reference_reports.py

# Audit artifacts, tests, figures.
& $py robust_reference_data.py
& $py robust_reference_audit.py mask slot runtime receiver hashes
& $py robust_reference_tests.py
& $py robust_reference_figures.py
& $py robust_reference_qualitative.py

# Independent S0 smoke outputs (separate *_smoke files), then receipts.
& $py robust_reference_infer.py --split test --configs 3M_L10 --variants D D1 R --batch-size 4 --smoke
& $py robust_reference_smoke.py --run-smoke

# Regression of the previous round after fixing its T8 hash-value comparison.
& $py real_digital_tests.py
```

`robust_reference_finalize.py` consumes the already-written float32 predictions and writes the full per-frame table. `robust_reference_reports.py` only reads that table. `robust_reference_audit.py` writes the K/A availability mask, full slot source/flow audit and runtime table.

Protocol highlights:

- At K (`frame % L == 0`) the online candidates read the measured digital frame, its actual receiver JSON and restored variants derived without the K-time analog frame; at A they read the measured analog frame, frozen SFP output and legal A neighbours. The strict loader enforces the schedule again at its first indexing layer.
- GT is used only for training-free val calibration (F2/F3 and D1/D3 selection), final scoring, displayed examples and clearly labelled oracle diagnostics. No test GT enters a candidate gate input.
- `R_K = round(w*D1_K + (1-w)*T_K)` with val-selected `w=1.0`; therefore `R_K == D1_K`. `PRAF(R)` was nevertheless run through its separately built R-key cache; D1 and R arrays/hashes and predictions are checked equal. Fixed-weight analog-assisted D3 collapsed to digital-only D1 on val; this is reported as a negative result, not hidden.
- SFP meta is fixed at training L=10; PRAF meta uses the test L. The SFP FP32 pass has clean GT as the metric target and is not repaired by a post-hoc script.
- Every arm uses the same 27 test scenes x 100 frames = 2,700 identities. `PRAF` non-reference counts are 2,160/2,430/2,565 for L5/10/20. Pooled PSNR is recomputed from pooled MSE, never from averaged PSNR.
- Bootstrap: 5,000 scene-cluster resamples, seed 20261213. For complete-video pooled PSNR, each resample recomputes both arms' MSE and then PSNR.
