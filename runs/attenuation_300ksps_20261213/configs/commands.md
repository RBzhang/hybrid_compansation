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

## 5. 评估与报告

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
