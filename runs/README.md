# 运行结果目录说明

本目录保存轻量级的实验配置和结果摘要。模型二进制 `*.pt` 与高频训练日志
`metrics.jsonl` 被 `.gitignore` 排除。

## 命名规则

```text
n0_<condition>_nonkey_v<version>       # 单帧 No-Key 基线
warp_<condition>_cleankey_v<version>  # Clean-Key ReferenceWarpNet
warp_gop<G>_<condition>_v<version>     # 指定 GOP 的 Warp
```

## 文件规则

| 文件 | 用途 |
|---|---|
| `config.json` | 训练使用的数据根目录、模型、步数、batch、GOP/Key 协议等 |
| `test_metrics.json` | 测试集平均 PSNR、SSIM、MS-SSIM、MAE 和输入指标 |
| `paired_significance_*.json` | 同一帧上的 N0/Warp 配对差异和 bootstrap 区间 |
| `gop_comparison_neg70.json` | GOP=5/10/20 的统一对比 |
| `key_pixel_robustness_*.json` | Key 像素错误比例下的推理鲁棒性 |
| `condition_reference_analysis_test.json` | 各损伤条件和参考帧时序难度分析 |
| `gpu_summary.json` | 运行吞吐和 GPU 资源摘要 |

`best.pt`、`last.pt` 和 `metrics.jsonl` 仍保留在本地运行目录中，便于继续训练
和复现实验，但不进入 Git。
