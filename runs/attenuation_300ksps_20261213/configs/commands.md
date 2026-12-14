# 300 kSPS 衰减实验：已执行命令（可复跑）

解释器：`C:\Users\ZY\.conda\envs\kun\python.exe`（Python 3.12.13 / torch 2.11.0+cu128 / cv2 5.0.0）。
所有命令在本仓库根目录执行；原始数据只读。

## 1. P0 审计

```powershell
& $py build_multi_channel_manifest.py --out runs/attenuation_300ksps_20261213 `
  --retransmission-csv runs/attenuation_300ksps_20261213/audit/300KSPS_90dB_retransmission_sources.csv `
  --hash full --raw-psnr full --workers 4
```

## 2. 图像缓存

```powershell
& $py build_multi_channel_cache.py --out data/multi_channel_cache `
  --manifest runs/attenuation_300ksps_20261213/manifest.csv.gz --include-clean --workers 4
```

## 3. A1 SFP（新五档、scratch，全 100 帧训练）

阶段 1（12k，lr 2e-4，HF 0.1，无 FFT）：

```powershell
& $py train_analog.py --dataset multi_channel --arch nafnet --base 32 `
  --conditions att_r300_a000,att_r300_a060,att_r300_a070,att_r300_a080,att_r300_a090 `
  --cache-root data/multi_channel_cache --gop 10 --include-keys `
  --steps 12000 --batch-size 16 --crop-size 128 --lr 2e-4 --weight-decay 1e-4 `
  --hf-weight 0.1 --fft-weight 0 --seed 1234 --eval-every 2000 `
  --val-subset-per-condition 400 --val-batch-size 8 --val-crop-size 0 `
  --out runs/attenuation_300ksps_20261213/a1_sfp
```

阶段 2（累计 24k，lr 1e-4，FFT 0.05，从阶段 1 的 `last.pt` 续训）：

```powershell
& $py train_analog.py --dataset multi_channel --arch nafnet --base 32 `
  --conditions att_r300_a000,att_r300_a060,att_r300_a070,att_r300_a080,att_r300_a090 `
  --cache-root data/multi_channel_cache --gop 10 --include-keys `
  --steps 24000 --batch-size 16 --crop-size 128 --lr 1e-4 --weight-decay 1e-4 `
  --hf-weight 0.1 --fft-weight 0.05 --seed 1234 --eval-every 2000 `
  --val-subset-per-condition 400 --val-batch-size 8 --val-crop-size 0 `
  --resume runs/attenuation_300ksps_20261213/a1_sfp/last.pt `
  --out runs/attenuation_300ksps_20261213/a1_sfp_24k
```

## 4. A1 teacher-only 先验 + 预对齐缓存（按条件流水线）

```powershell
& .\run_multi_channel_caches.ps1 `
  -SfpCheckpoint runs/attenuation_300ksps_20261213/a1_sfp_24k/best.pt `
  -Gops 10 -CpuWorkers 6
```

## 5. R0 固定权重诊断（历史权重，新域自建缓存）

```powershell
& .\run_multi_channel_r0.ps1
```

## 6. U1 十条件统一模型

SFP（十条件、全 100 帧、族内等权）：阶段 1 与阶段 2 同 A1，只是 `--conditions` 换成十条并加
`--family-balance`；历史五档的 noisy 数组仍在 `data/analog_cache`，由 `--analog-cache-root` 指向。

```powershell
$all = 'orig_r100,orig_r200,orig_r300,orig_r400,orig_r500,att_r300_a000,att_r300_a060,att_r300_a070,att_r300_a080,att_r300_a090'
& $py train_analog.py --dataset multi_channel --arch nafnet --base 32 --conditions $all `
  --cache-root data/multi_channel_cache --analog-cache-root data/analog_cache `
  --gop 10 --include-keys --family-balance --steps 12000 --batch-size 16 --crop-size 128 `
  --lr 2e-4 --weight-decay 1e-4 --hf-weight 0.1 --fft-weight 0 --seed 1234 --eval-every 2000 `
  --val-subset-per-condition 200 --val-batch-size 8 --val-crop-size 0 `
  --out runs/attenuation_300ksps_20261213/u1_sfp

& $py train_analog.py ... --steps 24000 --lr 1e-4 --fft-weight 0.05 `
  --resume runs/attenuation_300ksps_20261213/u1_sfp/last.pt `
  --out runs/attenuation_300ksps_20261213/u1_sfp_24k
```

缓存（十条件的 teacher-only 先验 + L=10 对齐 + 新五档 L=5/20 Key）：

```powershell
& .\run_multi_channel_u1.ps1 -Sfp runs/attenuation_300ksps_20261213/u1_sfp_24k/best.pt
```

PRAF（十条件、族内等权、L=10、48k + 4k SSIM）：

```powershell
& $py train_analog.py --dataset multi_channel --arch burstk --base 64 --conditions $all `
  --cache-root data/multi_channel_cache --analog-cache-root data/analog_cache `
  --restored-root data/multi_channel_restored_u1 --warped-root data/multi_channel_warped_u1 `
  --gop 10 "--neighbors=-3,-2,-1,1,2,3" --family-balance `
  --steps 48000 --batch-size 3 --crop-size 160 --lr 2e-4 --weight-decay 1e-4 `
  --hf-weight 0.1 --fft-weight 0.05 --ema-decay 0.999 --ema-start 1000 --eval-every 6000 `
  --val-subset-per-condition 200 --val-batch-size 3 --val-crop-size 128 --seed 1234 `
  --out runs/attenuation_300ksps_20261213/u1_praf
```

评测（十条件 L=10 + 新五档 L=5/20）：

```powershell
& .\run_multi_channel_eval.ps1 -Tag u1 `
  -Sfp runs/attenuation_300ksps_20261213/u1_sfp_24k/best.pt `
  -Praf runs/attenuation_300ksps_20261213/u1_praf_ssim/best_ema.pt `
  -Gops 5,10,20 -Conditions $all -SkipAllFrames
```

## 7. P1 消融（G1/G2/D1/D2/D3）

**G2（留出 90 dB）**：训练/验证只用 0/60/70/80；90 dB 只在前向推理时出现（权重冻结之后建缓存与评测）。

```powershell
$g2 = 'att_r300_a000,att_r300_a060,att_r300_a070,att_r300_a080'
$g2all = 'att_r300_a000,att_r300_a060,att_r300_a070,att_r300_a080,att_r300_a090'
# SFP 12k@2e-4 + 12k@1e-4(FFT 0.05)，四条件
& $py train_analog.py --dataset multi_channel --arch nafnet --base 32 --conditions $g2 `
  --cache-root data/multi_channel_cache --gop 10 --include-keys --steps 12000 `
  --batch-size 16 --crop-size 128 --lr 2e-4 --weight-decay 1e-4 --hf-weight 0.1 `
  --fft-weight 0 --seed 1234 --eval-every 2000 --val-subset-per-condition 200 `
  --val-batch-size 8 --val-crop-size 0 --out runs/attenuation_300ksps_20261213/g2_sfp
# 阶段 2：--steps 24000 --lr 1e-4 --fft-weight 0.05 --resume .../g2_sfp/last.pt --out .../g2_sfp_24k
# 缓存（五条件，90 dB 只在推理阶段出现）
& $py build_multi_channel_restored_cache.py --checkpoint runs/attenuation_300ksps_20261213/g2_sfp_24k/best.pt `
  --arch nafnet --base 32 --gop 10 --conditions $g2all --out data/multi_channel_restored_g2
& $py build_multi_channel_warped_cache.py --restored-root data/multi_channel_restored_g2 `
  --out data/multi_channel_warped_g2 --conditions $g2all --gops 10 "--offsets=-3,-2,-1,1,2,3"
# PRAF：四条件训练（48k + 4k SSIM），族内等权不需要（同族）
& $py train_analog.py --dataset multi_channel --arch burstk --base 64 --conditions $g2 `
  --cache-root data/multi_channel_cache --restored-root data/multi_channel_restored_g2 `
  --warped-root data/multi_channel_warped_g2 --gop 10 "--neighbors=-3,-2,-1,1,2,3" `
  --steps 48000 --batch-size 3 --crop-size 160 --lr 2e-4 --weight-decay 1e-4 --hf-weight 0.1 `
  --fft-weight 0.05 --ema-decay 0.999 --ema-start 1000 --eval-every 6000 `
  --val-subset-per-condition 200 --val-batch-size 3 --val-crop-size 128 --seed 1234 `
  --out runs/attenuation_300ksps_20261213/g2_praf
# 评测：五条件（90 dB 为留出），L=10
& .\run_multi_channel_eval.ps1 -Tag g2 -Sfp .../g2_sfp_24k/best.pt -Praf .../g2_praf_ssim/best_ema.pt `
  -Gops 10 -Conditions $g2all -RestoredRoot data\multi_channel_restored_g2 `
  -WarpedRoot data\multi_channel_warped_g2 -SkipAllFrames
```

**G1（留出 70 dB）**：同上，训练/验证用 0/60/80/90，评测时 70 dB 为留出（`g1_*` 目录）。

**D2（误差结构）**：`analyze_multi_channel_error_structure.py`，固定测试子集（场景 243–246，
L=10，每条件 360 帧），指标为残差 lag-1 横/纵相关、行均值残差 SD、灰度分箱偏置、低/高频 RMSE、
相邻帧时间差误差。

**D3（估流可靠性）**：`analyze_multi_channel_alignment.py`，对 0/80/90 比较 noisy / prior / clean
三种估流源的 Key 对齐质量（对 GT）、前后向一致性（遮挡代理）以及与逐帧 PRAF 增益的相关性；
构建器新增 `--flow-source {restored,clean,noisy}` 可做 oracle Key 缓存的诊断手臂。

**D1（专用单帧先验）**：0/80/90 各训一个专用 SFP（12k 步、lr 2e-4、单条件、同骨干/同划分），
与共享 A1 SFP 在同一测试帧上配对。预算说明：专用模型每档 12k 步（单条件），共享 A1 为 24k 步覆盖
五档（每档等效 ≈4.8k 步），因此专用模型的**每档**预算约为共享模型的 2.5 倍。

```powershell
foreach ($c in 'att_r300_a000','att_r300_a080','att_r300_a090') {
  & $py train_analog.py --dataset multi_channel --arch nafnet --base 32 --conditions $c `
    --cache-root data/multi_channel_cache --gop 10 --include-keys --steps 12000 `
    --batch-size 16 --crop-size 128 --lr 2e-4 --weight-decay 1e-4 --hf-weight 0.1 `
    --fft-weight 0 --seed 1234 --eval-every 3000 --val-subset-per-condition 400 `
    --val-batch-size 8 --val-crop-size 0 --out "runs/attenuation_300ksps_20261213/d1_sfp_$c"
}
# 同帧评测（只用 SFP，不需要参考缓存）
& $py evaluate_multi_channel.py --split test --gop 10 --methods sfp `
  --conditions att_r300_a000 --sfp-checkpoint runs/attenuation_300ksps_20261213/d1_sfp_att_r300_a000/best.pt `
  --cache-root data/multi_channel_cache --out runs/attenuation_300ksps_20261213/metrics/d1_specialist_a000.json
```

**D3 的 oracle 手臂**（诊断）：

```powershell
& $py build_multi_channel_warped_cache.py --restored-root data/multi_channel_restored `
  --out data/multi_channel_warped --conditions <5> --gops 10 "--offsets=-3,-2,-1,1,2,3" `
  --keys-only --flow-source clean --force
& $py evaluate_multi_channel.py --split test --gop 10 --methods sfp,praf ... `
  --out runs/attenuation_300ksps_20261213/metrics/a1_oracleflow_l10.json
# 之后用默认 --flow-source restored 重建 Key 缓存以恢复出厂状态
```

## 8. 评估与报告

```powershell
& .\run_multi_channel_eval.ps1 -Tag a1 `
  -Sfp runs/attenuation_300ksps_20261213/a1_sfp_24k/best.pt `
  -Praf runs/attenuation_300ksps_20261213/a1_praf/best_ema.pt `
  -Gops 5,10,20

& $py reference_only_multi_channel.py --split test --gop 10 `
  --out runs/attenuation_300ksps_20261213/metrics/reference_only_l10.json

& $py build_multi_channel_report.py `
  --manifest runs/attenuation_300ksps_20261213/metrics/report_manifest_a1.json
```

## 9. 第二轮修订（2026-12-14，P0-A1/A2/A3/B1/B2、P1-A、P1-B、§8）

新代码与输出均在 `runs/attenuation_300ksps_20261213/revision_20261214/`，不覆盖旧文件。

```powershell
# P0-A2: fixed SFP metadata audit + re-evaluation (PRAF untouched)
& $py revision_audit_sfp_metadata.py
& $py revision_reeval_sfp.py                 # A1 L5/L20, R0 L10 + U1/G1/G2 regression

# P0-A3: slot audit / cache manifest v2 / provenance reconciliation / builder tests
& $py revision_audit_a3.py
& $py revision_test_cache_builder.py

# P0-B1: U1 ten-condition test caches + density/full-video/reference-only
& $py revision_prepare_u1_test_cache.py
& $py revision_u1_density.py

# P0-B2: retransmission sensitivity T/C/W/W-all
& $py revision_retransmission_sensitivity.py

# §8 supplements
& $py revision_heldout_vs_a1.py
& $py revision_d1_ci.py

# P1-A: source ablation M0-M3 (frozen U1, L10, 0/80/90, 27 test scenes)
& $py revision_source_ablation.py --build --evaluate --assemble

# P1-B: D2 U1 full-test error structure (27 scenes x 5 conditions)
& $py analyze_multi_channel_error_structure.py `
  --sfp runs/attenuation_300ksps_20261213/u1_sfp_24k/best.pt `
  --praf runs/attenuation_300ksps_20261213/u1_praf_ssim/best_ema.pt `
  --conditions att_r300_a000,att_r300_a060,att_r300_a070,att_r300_a080,att_r300_a090 `
  --scenes 243,244,245,246,247,248,249,250,251,252,253,254,255,256,257,258,259,260,261,262,263,264,265,266,267,268,269 `
  --scene-list 243,244,245,246,247,248,249,250,251,252,253,254,255,256,257,258,259,260,261,262,263,264,265,266,267,268,269 `
  --sfp-meta-gop 10 --cache-root data/multi_channel_u1_test/cache `
  --analog-cache-root data/multi_channel_u1_test/cache `
  --restored-root data/multi_channel_u1_test/restored --warped-root data/multi_channel_u1_test/warped `
  --out runs/attenuation_300ksps_20261213/revision_20261214/metrics/error_structure_u1.json `
  --csv-out runs/attenuation_300ksps_20261213/revision_20261214/metrics/error_structure.csv `
  --scene-csv runs/attenuation_300ksps_20261213/revision_20261214/metrics/error_structure_scenes.csv
& $py revision_d3_distance.py
& $py revision_check_numbers.py
```
