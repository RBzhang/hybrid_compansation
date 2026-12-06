# 可视化示例说明

> **2026-12-06 状态**：§"可视化示例"与 §"网络结构图"属于旧线（MetaIoT）。
> `key_robustness.png` 属于当前主线，见文末。

## 可视化示例（旧线）

这些 PNG 是由 `generate_visual_examples.py` 从 -70dB 测试集生成的定性结果。
每张图包含：

1. 输入 No-Key；
2. clean 原始目标；
3. N0 单帧恢复；
4. Warp + Clean-Key 恢复；
5. 四列对应的同一局部细节放大。

文件名中的序列和帧号对应测试 manifest。`examples.json` 记录 checkpoint、PSNR
和细节框坐标。重新生成时使用：

```powershell
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'
& $py generate_visual_examples.py `
  --data-root 'data/metaiot_received_dataset' `
  --n0-checkpoint '.\runs\n0_neg70_nonkey_v1\best.pt' `
  --warp-checkpoint '.\runs\warp_neg70_cleankey_v2_20k\best.pt' `
  --condition '-70dB' `
  --array-cache-root '.\data/array_cache_severe' `
  --out-dir '.\docs\figures'
```

## 网络结构图

`architecture_overview.png` 和 `architecture_overview.svg` 是由
`generate_architecture_figure.py` 生成的论文风格结构示意图，包含：

1. 当时的主模型 ReferenceWarpNet 的 No-Key 分支、双向 Clean-Key 分支、多尺度
   flow/offset 对齐、metadata gate、Key memory 和残差解码；
2. NAFNet 单帧 baseline 的三层编码器、middle blocks、跳连解码器和全局残差输出。

`routing_threshold_sweep.png` 由 `experiment_quality_routing.py --figure` 生成：
横轴是"低于该估计输入 PSNR 就改用 window v2"的阈值，纵轴是 5 条件聚合 PSNR，
含条件级路由、两种帧级路由以及单模型/逐帧 oracle 的水平线（见
`docs/QUALITY_ROUTING_2026-11-27.md`）。

注意：当前主模型多帧 `window` v3 的结构图尚未生成（`generate_architecture_figure.py`
目前只画 ReferenceWarpNet 与 NAFNet；`window` v2 的图件同样没有），是待补的图件。

重新生成：

```powershell
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'
& $py '.\docs\figures\generate_architecture_figure.py'
```

## Key 退化敏感度曲线（当前主线）

`key_robustness.png` 由 `plot_key_robustness.py` 生成，输入是
`evaluate_analog_key_robustness.py` 的扫描结果（`runs/key_robustness_gop{5,10}.json`）。
横轴是 Key PSNR（相对 clean Key），纵轴是恢复 PSNR（五档速率平均）；每条曲线是
一类退化（高斯噪声、量化、块丢失、遮挡、平移、旋转），另画 clean Key 与
"Key=prior（≈无 Key）"两条水平线。对应 `docs/ANALOG_ADAPTATION.md` §6.21。

`key_robustness_degaware_gop10.png` 是 §6.22 的"训练前后"对比图：实线是 clean-Key
基线（`runs/key_robustness_gop10_base.json`），虚线是 Key 退化感知模型
（`runs/key_robustness_gop10_deg.json`），同一批 2,000 帧、同一组退化抽样。
可以直观看到：clean 端两条水平线几乎重合，而 Key 变差时虚线整体抬高
（噪声 20 dB 时从 24.04 抬到 28.04）。

重新生成：

```powershell
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'
& $py plot_key_robustness.py `
  --inputs "GOP10=runs\key_robustness_gop10.json" "GOP5=runs\key_robustness_gop5.json" `
  --out 'docs\figures\key_robustness.png'

& $py plot_key_robustness.py `
  --inputs "clean-Key baseline=runs\key_robustness_gop10_base.json" `
           "degradation-aware=runs\key_robustness_gop10_deg.json" `
  --title 'Key-degradation sensitivity, GOP=10 (2,000 frames)' `
  --out 'docs\figures\key_robustness_degaware_gop10.png'
```
