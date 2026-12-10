# A4: 六类参考退化组合图

**目标**：Redraw the Key-degradation sensitivity as six families (noise, quantisation, block loss, occlusion, shift, rotation).

**协议**：Reads the fixed-seed sweeps runs/key_robustness_gop{5,10}_{base,deg}.json; 400 frames/rate; loss = each model's own clean-Key PSNR minus the degraded PSNR; 22 conditions verified present in all four runs.

## 产物

- `data.csv`
- `figures\da_minus_base.pdf`
- `figures\da_minus_base.png`
- `figures\key_robustness_6panel.pdf`
- `figures\key_robustness_6panel.png`
- `manifest.json`
- `summary.json`

## 边界与注意事项

- Because the loss is referenced to each model's own clean PSNR, the DA-base deltas differ from the absolute-PSNR deltas printed in docs/ANALOG_ADAPTATION.md 6.22 (e.g. noise 30 dB, GOP 5: +1.85 dB here vs +1.56 dB in the doc). Both are correct under their own definition.
- Perturbing an independent key slot does not damage every GT-derived reference slot, as the plan notes.

环境：9f69a3d7c6bb5b2bf806b4d8bf68af8ca39eb1ce / torch 2.11.0+cu128 / NVIDIA GeForce RTX 5070 Ti Laptop GPU / 2026-12-10T10:58:09+00:00

完整命令、校验和与文件清单见 `manifest.json`。
