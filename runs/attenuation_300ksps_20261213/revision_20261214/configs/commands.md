# 2026-12-14 第二轮修订：实际执行命令

解释器：`C:\Users\ZY\.conda\envs\kun\python.exe`（下记 `$py`）。工作目录：仓库根。
完整旧命令见 `../../configs/commands.md` §9（本文件是同内容的修订目录副本）。

```powershell
# P0-A2
& $py revision_audit_sfp_metadata.py
& $py revision_reeval_sfp.py
& $py revision_audit_regression.py

# P0-A3
& $py revision_audit_a3.py
& $py revision_test_cache_builder.py

# P0-B1
& $py revision_prepare_u1_test_cache.py
& $py revision_u1_density.py

# P0-B2
& $py revision_retransmission_sensitivity.py

# §8
& $py revision_heldout_vs_a1.py
& $py revision_d1_ci.py

# P1-A
& $py revision_source_ablation.py --build --evaluate --assemble

# P1-B
& $py analyze_multi_channel_error_structure.py `
  --sfp runs/attenuation_300ksps_20261213/u1_sfp_24k/best.pt `
  --praf runs/attenuation_300ksps_20261213/u1_praf_ssim/best_ema.pt `
  --conditions att_r300_a000,att_r300_a060,att_r300_a070,att_r300_a080,att_r300_a090 `
  --scenes 243,244,245,246,247,248,249,250,251,252,253,254,255,256,257,258,259,260,261,262,263,264,265,266,267,268,269 `
  --scene-list 243,244,245,246,247,248,249,250,251,252,253,254,255,256,257,258,259,260,261,262,263,264,265,266,267,268,269 `
  --sfp-meta-gop 10 `
  --cache-root data/multi_channel_u1_test/cache --analog-cache-root data/multi_channel_u1_test/cache `
  --restored-root data/multi_channel_u1_test/restored --warped-root data/multi_channel_u1_test/warped `
  --out runs/attenuation_300ksps_20261213/revision_20261214/metrics/error_structure_u1.json `
  --csv-out runs/attenuation_300ksps_20261213/revision_20261214/metrics/error_structure.csv `
  --scene-csv runs/attenuation_300ksps_20261213/revision_20261214/metrics/error_structure_scenes.csv
& $py revision_d2_bootstrap.py
& $py revision_d3_distance.py
& $py revision_lowgain_examples.py
& $py revision_check_numbers.py
```

关键权重（冻结）：U1 SFP `u1_sfp_24k/best.pt`（raw 24k）、U1 PRAF `u1_praf_ssim/best_ema.pt`
（EMA 52k）、A1 SFP `a1_sfp_24k/best.pt`、A1 PRAF `a1_praf_ssim/best_ema.pt`、R0 SFP
`analog_nafnet_24k_fft_v1/best.pt`（gop=5）、R0 PRAF `analog_burstk6_base64_48k_ssim_v1/best_ema.pt`；
SHA-256 见 `../checkpoints_index.csv` 与各 `metrics/*.json` 的 `models` 字段。

```powershell
# per-scene U1 means and reference-only per-frame/per-scene dumps
& $py revision_u1_per_scene.py
foreach ($L in 5,10,20) {
  & $py reference_only_multi_channel.py --split test --gop $L --cache-root data/multi_channel_cache `
    --out "runs/attenuation_300ksps_20261213/revision_20261214/metrics/reference_only_l$L.json" `
    --samples-out "runs/attenuation_300ksps_20261213/revision_20261214/metrics/reference_only_l$L.csv.gz" `
    --scene-out "runs/attenuation_300ksps_20261213/revision_20261214/metrics/reference_only_l${L}_scenes.csv"
}
& $py revision_figures.py
```

```powershell
& $py revision_retransmission_models.py     # U1 L5/10/20 + G1/G2 L10 masks
```
