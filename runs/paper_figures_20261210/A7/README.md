# A7: 模型复杂度与耗时

**目标**：Parameters, batch-1 latency and peak VRAM for SFP and PRAF, plus the offline Farneback cost.

**协议**：Same GPU, 320x240, batch 1, fp16 autocast, warm-up then 30 timed iterations; Farneback on CPU with the shipped parameters.

## 产物

- `figures\complexity.pdf`
- `figures\complexity.png`
- `manifest.json`
- `profile.json`

## 边界与注意事项

- The compute time is not a radio delivery latency.
- The two-seed ensemble is four PRAF forward passes, not a wider network.

环境：9f69a3d7c6bb5b2bf806b4d8bf68af8ca39eb1ce / torch 2.11.0+cu128 / NVIDIA GeForce RTX 5070 Ti Laptop GPU / 2026-12-10T10:58:09+00:00

完整命令、校验和与文件清单见 `manifest.json`。
