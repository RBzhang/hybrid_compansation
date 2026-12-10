# A2: 五档主实验：配对增益、质量分布、定性样本

**目标**：Main comparison at L=5 with fixed weights: Raw / SFP-12k / SFP-24k / gated fusion / PRAF / two-seed ensemble.

**协议**：L=5, 27 test scenes, 2160 No-Key frames/rate (10,800 total); paired by (scene, frame, rate); scene-cluster bootstrap 5,000x, seed 20261210.

## 产物

- `data.csv`
- `dumps\praf_l5.json`
- `dumps\praf_l5.samples.jsonl`
- `dumps\prior12k_l5.json`
- `dumps\prior12k_l5.samples.jsonl`
- `dumps\prior24k_l5.json`
- `dumps\prior24k_l5.samples.jsonl`
- `figures\ecdf_by_rate.pdf`
- `figures\ecdf_by_rate.png`
- `figures\paired_gains.pdf`
- `figures\paired_gains.png`
- `figures\psnr_by_rate.pdf`
- `figures\psnr_by_rate.png`
- `figures\qualitative.pdf`
- `figures\qualitative.png`
- `manifest.json`
- `qualitative.json`
- `summary.json`

## 边界与注意事项

- The gated-fusion and ensemble numbers are aggregates only: the gated v3 weights were deleted in the 2026-12-06 cleanup and the ensemble script does not write per-frame dumps, so no paired test is possible for them.
- Q25 in the plan is reported here both as the 25th PSNR percentile and as the >=25 dB pass rate; the definitions are stated in summary.json.

环境：9f69a3d7c6bb5b2bf806b4d8bf68af8ca39eb1ce / torch 2.11.0+cu128 / NVIDIA GeForce RTX 5070 Ti Laptop GPU / 2026-12-10T10:58:09+00:00

完整命令、校验和与文件清单见 `manifest.json`。
