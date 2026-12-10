# A6: 严格无数字参考的固定权重消融

**目标**：Measure the model when no GT-derived pixel is available: every reference slot becomes the SFP of the received frame at that time.

**协议**：L=5, 27 test scenes; all 8 slots = restored[ref_frame], warped by Farneback from the raw target; fixed PRAF weights.

## 产物

- `build_summary.json`
- `figures\analog_only.pdf`
- `figures\analog_only.png`
- `manifest.json`
- `praf_analog_all.json`
- `praf_analog_all.samples.jsonl`
- `summary.json`

## 边界与注意事项

- This is an out-of-distribution ablation with fixed weights, not a retrained pure-analog baseline.
- evaluate_analog.py --ref-mode keys-off only replaces the independent Key slots; this task exists because the neighbour slots that land on a Key position still carried GT pixels.
- figures/analog_only.png places the ablation next to Raw / SFP / hybrid.

环境：9f69a3d7c6bb5b2bf806b4d8bf68af8ca39eb1ce / torch 2.11.0+cu128 / NVIDIA GeForce RTX 5070 Ti Laptop GPU / 2026-12-10T10:58:09+00:00

完整命令、校验和与文件清单见 `manifest.json`。
