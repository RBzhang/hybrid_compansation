# A3: 参考间隔公共目标帧对照

**目标**：Remove the evaluation-set confound: compare L=5/10/20 only on frames that are No-Key under all three intervals (frame % 5 != 0).

**协议**：REDS: PRAF dumps at L=5/10/20, 2160 common frames/rate. Xiph: per-fold dumps of the L20/L10/L5-trained models on common frames; cells that were never run stay empty.

## 产物

- `data.csv`
- `dumps\praf_l20.json`
- `dumps\praf_l20.samples.jsonl`
- `figures\density_paired.pdf`
- `figures\density_paired.png`
- `figures\density_reds.pdf`
- `figures\density_reds.png`
- `figures\density_xiph.pdf`
- `figures\density_xiph.png`
- `manifest.json`
- `summary.json`

## 边界与注意事项

- Xiph cells L10@L20, L5@L20 and L5@L10 do not exist and were not faked.
- Fold-wise spread is not a confidence interval; per-scene paired differences are reported instead.

环境：9f69a3d7c6bb5b2bf806b4d8bf68af8ca39eb1ce / torch 2.11.0+cu128 / NVIDIA GeForce RTX 5070 Ti Laptop GPU / 2026-12-10T10:58:09+00:00

完整命令、校验和与文件清单见 `manifest.json`。
