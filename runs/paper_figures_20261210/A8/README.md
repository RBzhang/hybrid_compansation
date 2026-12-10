# A8: 统一参考派生槽退化（可选）

**目标**：Degrade the reference *sources* (clean Key, restored neighbour) with one fixed-seed perturbation, re-align, and measure the fixed-weight PRAF.

**协议**：L=5, 27 test scenes; conditions 30 dB noise / 20 dB noise / 30% 8x8 block loss; one CRC32-seeded draw per (condition, rate, scene, frame, slot); Farneback from the SFP target after degradation, as shipped.

## 产物

- `build_summary.json`
- `figures\a8_unified.pdf`
- `figures\a8_unified.png`
- `praf_drop30.json`
- `praf_drop30.samples.jsonl`
- `praf_noise20.json`
- `praf_noise20.samples.jsonl`
- `praf_noise30.json`
- `praf_noise30.samples.jsonl`
- `summary.json`

## 边界与注意事项

- This is the source-side counterpart of A4's slot-side sweep, not a real digital bit-error model.
- Fixed-weight out-of-distribution ablation, like A6; not a retrained robust baseline.

环境：9f69a3d7c6bb5b2bf806b4d8bf68af8ca39eb1ce / torch 2.11.0+cu128 / NVIDIA GeForce RTX 5070 Ti Laptop GPU / 2026-12-10T10:58:09+00:00

完整命令、校验和与文件清单见 `manifest.json`。
