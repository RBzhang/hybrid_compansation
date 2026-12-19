# 2026-12-19 P0-fix round — executed commands

Repository `C:\baidunetdiskdownload\kfm_restore_baseline`, branch `feat/analog-v3`, input task commit `d645c0e`.
Interpreter `C:\Users\ZY\.conda\envs\kun\python.exe`. Active namespace defaults to `p0fix`; archived first-round data/results are read-only and never overwritten.

```powershell
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'
git fetch origin --prune
git pull --ff-only

# New namespace digital val (four rates) + test, strict A prior, median3.
& $py robust_reference_build.py digital --splits val test
& $py robust_reference_build.py prior --splits val test
& $py robust_reference_build.py select-median
& $py robust_reference_build.py median --splits val test

# Corrected midpoint T plus T-average and legacy wrong-sign diagnostic.
& $py robust_reference_build.py temporal --splits val --gops 10
& $py robust_reference_build.py temporal --splits test --gops 5 10 20
& $py robust_reference_calibrate.py          # w grid + T direct metrics + F2 alpha (.75)

# New namespace R/neighbor/base/key warps (all D/D1/R/B4 caches independently built).
& $py robust_reference_build.py restored --splits val test
& $py robust_reference_build.py neighbors --splits val test --workers 6
& $py robust_reference_build.py keys --splits val --configs 3M_L10 --variants D D1 R --workers 6
& $py robust_reference_build.py keys --splits test --configs 3M_L5 3M_L10 3M_L20 1M_L10 2M_L10 4M_L10 --variants D D1 R --workers 6

# D/D1/R new cache hashes equal archived values; T-independent predictions were
# copied with sha256 receipts. New T-dependent features/gates were NOT reused.
# New B4 digital adaptive selection (val-only fit/OOF, then frozen test):
& $py robust_reference_digital.py calibrate
& $py robust_reference_digital.py apply
& $py robust_reference_build.py keys --splits test --configs 3M_L5 3M_L10 3M_L20 1M_L10 2M_L10 4M_L10 --variants B4 --workers 6
& $py robust_reference_infer.py --split test --configs 3M_L5 3M_L10 3M_L20 4M_L10 2M_L10 1M_L10 --variants B4 --batch-size 4

# Recompute all T-dependent receiver-visible features and refit ridge gates on val only.
& $py robust_reference_features.py --splits val --configs 3M_L10 --variants D D1
& $py robust_reference_features.py --splits test --configs 3M_L5 3M_L10 3M_L20 1M_L10 2M_L10 4M_L10 --variants D D1
& $py robust_reference_gate.py --variants D D1

# New 20-arm per-frame metrics (324,000 rows) and corrected reports.
& $py robust_reference_finalize.py
& $py robust_reference_reports.py
& $py robust_reference_p0fix_digital_report.py
& $py robust_reference_p0fix_audit.py

# Independent S0 smoke in new namespace.
& $py robust_reference_infer.py --split test --configs 3M_L10 --variants D D1 R --batch-size 4 --smoke
& $py robust_reference_smoke.py --run-smoke

# Audits, tests, figures.
& $py robust_reference_data.py
& $py robust_reference_audit.py mask slot runtime receiver hashes
& $py robust_reference_p0fix_tests.py
& $py robust_reference_figures.py
& $py robust_reference_qualitative.py
& $py robust_reference_p0fix_figures.py
```

Key protocol details:

- `target_to_source_displacement`: solve `w=-tau*F(x+w)` by 12 fixed-point iterations and sample the source at `x+w`; interior τ=.5, exact for constant translation. The archived legacy `+.5F` is retained only as a wrong-direction diagnostic and excluded from candidates.
- T-average = unaligned arithmetic average of the same legal A SFP neighbours. One-sided k=0 holds the only legal right neighbour A1 for corrected/average/legacy.
- Val cleaned w grid and T metrics: see `configs/val_calibration.json`. w still 1.0, so R≡D1 by hash and all resulting PRAF predictions are hash-equivalent. This is not analog assistance; it is a negative result.
- D-select uses only configured bit_rate and current legal digital frame/JSON. Val OOF grouped by six scene folds on 1 Mbps selects ridge λ=3.0; it freezes a soft β model for 1 Mbps. Val shows median3 better on every frame at 2/3/4 Mbps, so those rates freeze β=1. Test never chooses the policy.
- New gate features depend on corrected T and are regenerated; old gate coefficients are not reused. F3/H1 and H5 are refit on val only.
- Stats fixes: true `count_nonzero(mask)` N, absolute pooled PSNR from masked sum/n, infinity-aware win/tie/loss denominators, explicit unfused P candidate diagnostics. Pooled CI resamples 27 scenes 5,000 times seed20261213 and recomputes both arms' MSE.
- Runtime/lookahead: PRAF remains bidirectional L−1 frames; T-dependent gate features read T at next K, which uses the legal A frame after that K, extending overall offline lookahead to L frames. Not real-time.
