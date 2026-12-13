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

## 7. 评估与报告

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
