# A5: Xiph 逐序列分布与运动分层

**目标**：Per-scene gain, Key-density benefit and a motion stratification for the 32 Xiph scenes.

**协议**：Reuses runs/xiph_cv_paired.json and runs/xiph_cv_density_paired.json; adds a GT temporal-difference motion proxy sampled every 3 frames from data/xiph_cache/clean.npy; Spearman rank correlation over 32 scenes.

## 产物

- `data.csv`
- `figures\xiph_scenes.pdf`
- `figures\xiph_scenes.png`
- `manifest.json`
- `summary.json`

## 边界与注意事项

- Correlation is not causation: motion is confounded with texture and with the acquisition quality of each scene.

环境：9f69a3d7c6bb5b2bf806b4d8bf68af8ca39eb1ce / torch 2.11.0+cu128 / NVIDIA GeForce RTX 5070 Ti Laptop GPU / 2026-12-10T10:58:09+00:00

完整命令、校验和与文件清单见 `manifest.json`。
