# A1: 原始目标与 SFP 估流严格对照

**目标**：Show whether the alignment flow should be estimated from the 24k single-frame prior (shipped) rather than from the raw received frame.

**协议**：L=10, 27 REDS test scenes, 2430 No-Key targets/rate; six neighbours (t+-1..3) + previous/next Key; Farneback at flow-scale 0.5, same remap as build_analog_warped_cache.py; four variants: none / raw target / SFP target / GT target (oracle).

## 产物

- `alignment_summary.json`
- `dumps\praf_gt_all.samples.jsonl`
- `dumps\praf_gt_keys.samples.jsonl`
- `dumps\praf_raw_all.samples.jsonl`
- `dumps\praf_raw_keys.samples.jsonl`
- `figures\alignment_quality.pdf`
- `figures\alignment_quality.png`
- `figures\flow_source_final.pdf`
- `figures\flow_source_final.png`
- `final_comparison.json`
- `manifest.json`
- `praf_gt_all.json`
- `praf_gt_keys.json`
- `praf_raw_all.json`
- `praf_raw_keys.json`
- `ref_quality.csv`
- `summary.json`

## 边界与注意事项

- GT-target flow is an oracle and cannot be deployed.
- The reference PSNR is measured against the clean target, so a neighbour at another time cannot match it even with a perfect flow.
- The PRAF swap is a fixed-weight out-of-distribution intervention; the model was trained on the shipped SFP-flow cache.

环境：9f69a3d7c6bb5b2bf806b4d8bf68af8ca39eb1ce / torch 2.11.0+cu128 / NVIDIA GeForce RTX 5070 Ti Laptop GPU / 2026-12-10T10:58:09+00:00

完整命令、校验和与文件清单见 `manifest.json`。
