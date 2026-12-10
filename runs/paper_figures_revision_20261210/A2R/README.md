# A2R: 联合质量达标率、场景 CI 与对照模型口径

Q25 = PSNR>=25 且 SSIM>=0.90；Q30 = PSNR>=30 且 SSIM>=0.95；从第一轮逐帧表重算，不再用 PSNR 单门槛冒名。

## 关键数字

- raw: PSNR 21.070，Q25 0.0%，Q30 0.0%
- sfp12k: PSNR 24.077，Q25 0.0%，Q30 0.0%
- sfp24k: PSNR 24.320，Q25 0.1%，Q30 0.0%
- praf: PSNR 30.653，Q25 71.4%，Q30 24.9%

## 产物

- `data.csv`
- `figures\gates.pdf`
- `figures\gates.png`
- `summary.json`
