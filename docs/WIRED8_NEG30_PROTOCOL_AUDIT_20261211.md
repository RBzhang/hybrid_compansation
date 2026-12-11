# −30 dB 训练/测试同条件核查（2026-12-11）

本轮“同条件”按**模型结构、训练步数/超参、数据 split、验证与测试口径**核查；采集时间不作为比较条件。

## 1. NAFNet（SFP）

| 条件 | 步数 | batch | crop | lr | seed | 验证 | 测试 |
|---|---:|---:|---:|---:|---:|---|---|
| 0/−10/−20 | 10,000 | 16 | 128 | 2e-4 | 1234 | full val, best PSNR | full 320×180, 2,430 non-key |
| **−30** | **10,000** | **16** | **128** | **2e-4** | **1234** | **full val, best PSNR** | **full 320×180, 2,430 non-key** |
| −40/−50（历史） | 10,000 | 16 | 128 | 2e-4 | 1234 | 32 val batches | full 320×180, 2,430 non-key |

- −30 与 0/−10/−20 完全对齐；−40/−50 的 `val_batches=32` 是历史差异，未用于 −30 的调参。
- 官方 `evaluate.py` 默认 `--crop-size 128`，与七档全帧口径不一致；已用 `--crop-size 0` 重跑：
  **PSNR 30.2124 / input 23.4593 / SSIM 0.9025 / n=2,430**。
- 之前中心裁剪的 30.0147 已废弃；自定义全帧结果与官方全帧一致。

## 2. 专用 v3（Specialist）

七档 W1 的 Specialist 使用 v3、18k 总步数（10k base → 14k SSIM0.15 → 18k SSIM0.3 或 18k mismatch）。
−30 原先没有专用权重，现已按 0/−10/−20 的 **18k SSIM-heavy** 配方补训：

- 10k：lr 2e-4，SSIM 0，batch16/crop128/seed1234，full val。
- 14k：resume，lr 5e-5，SSIM 0.15。
- 18k：resume，lr 5e-5，SSIM 0.3。
- 测试：full 320×180、2,430 non-key、固定 split；不在 test 上调参。
- 结果：**PSNR 31.4593、SSIM 0.9207、Q25 87.94%**（`runs/window_v3_neg30_ssim_heavy_v1/test_best.json`）；W1 已填入。

## 3. 共享 PRAF-S

- 使用固定 `runs/window_v3_mixed_distill_nofilm_heavy_275k/best.pt`，与七档相同，未重训。
- 输入：新 NAFNet −30 修复缓存 + Farneback 预对齐 + L2/L1/L0/L1/L2 六个参考槽 + L10。
- `CONDITION_TO_ID` 没有 −30，loader 回退到 0；最终模型无 FiLM。用 `--meta-condition-id 3` 重跑为
  **31.4891 dB**，默认 0 为 **31.4888 dB**，差 0.0003 dB，条件槽不影响结论。
- −30 是固定权重的新增条件测试，不是八档联合训练。

## 4. 数据与 split

- 同源/同几何/同 split：`source/` 与 `clean/` 27,000/27,000 SHA256 一致；−30 复制 27,000 帧 0 不匹配；
  270×100、320×180、同一 ordinal 映射；216/27/27 split、GOP=10、2,160 参考/19,440 模拟。
- 采集时间不参与条件判断。

## 5. 结论

- NAFNet −30、专用 v3 −30、共享 PRAF-S 均按与其他档相同或等价的模型/步数/测试口径执行。
- 专用 v3 结果补齐后，W1 不再有 Specialist 空缺。
- 仍未补：W4 −30 错配/偏移诊断（selected 七档）；W-S4 插值基线 deferred。
