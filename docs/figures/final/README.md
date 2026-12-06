# 最终单模型的定性示例（2026-12-05）

这些图由 `make_final_figures.py` 生成，权重为最终交付的单模型
`runs/window_v3_mixed_distill_nofilm_heavy_275k/best.pt`。每张图的四列依次是：

```text
input        当前 No-Key 接收帧
single-frame NAFNet 单帧先验
final        最终单模型输出
clean        干净目标
```

上排是整帧（320×180），下排是误差最大区域的 64×64 放大（5× 最近邻）。

每个条件选三帧：与 NAFNet 相比的**中位增益**、**95 分位增益**、**2 分位增益**
（后两者用于展示成功与困难样本）。

| 条件 | 文件 | 序列/帧 | ΔPSNR vs NAFNet |
|---|---|---|---|
| 0 dB | `0dB_median.png` | 268 / 54 | +1.44 |
| 0 dB | `0dB_high.png` | 248 / 92 | +2.87 |
| 0 dB | `0dB_low.png` | 266 / 51 | +0.08 |
| −60 dB | `neg60dB_median.png` | 254 / 28 | +2.13 |
| −60 dB | `neg60dB_high.png` | 249 / 42 | +4.69 |
| −60 dB | `neg60dB_low.png` | 259 / 63 | +0.00 |
| wireless | `wireless_median.png` | 269 / 13 | +2.12 |
| wireless | `wireless_high.png` | 249 / 29 | +4.45 |
| wireless | `wireless_low.png` | 246 / 51 | −0.02 |

对应的逐帧元数据在 `*_manifest.json`。
