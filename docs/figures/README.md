# 可视化示例说明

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
$py = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe'
& $py generate_visual_examples.py `
  --data-root 'C:\baidunetdiskdownload\datakun\metaiot_received_dataset' `
  --n0-checkpoint '.\runs\n0_neg70_nonkey_v1\best.pt' `
  --warp-checkpoint '.\runs\warp_neg70_cleankey_v2_20k\best.pt' `
  --condition '-70dB' `
  --array-cache-root '.\array_cache_severe' `
  --out-dir '.\docs\figures'
```
