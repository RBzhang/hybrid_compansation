# GOP ablation on the corrected manifests (-70dB, full frame)

Warp retrained for each GOP on its own corrected metadata view; N0 is the same
checkpoint evaluated on the same No-Key frames. Paired bootstrap: 5,000 draws.

| GOP | 帧数 | N0 PSNR | Warp PSNR | 增益 | 95% CI | 胜率 | N0 SSIM | Warp SSIM | ΔSSIM | ΔMS-SSIM | ΔMS-SSIM 95% CI |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| 5 | 2,160 | 23.055 | 24.730 | **+1.675** | [+1.598, +1.753] | 86.2% | 0.6593 | 0.7445 | +0.0851 | +0.0408 | [+0.0390, +0.0427] |
| 10 | 2,430 | 23.051 | 24.020 | **+0.969** | [+0.922, +1.018] | 86.7% | 0.6590 | 0.7138 | +0.0548 | +0.0275 | [+0.0262, +0.0288] |
| 20 | 2,565 | 23.055 | 23.257 | **+0.203** | [+0.168, +0.237] | 57.4% | 0.6591 | 0.6685 | +0.0094 | +0.0067 | [+0.0059, +0.0076] |

