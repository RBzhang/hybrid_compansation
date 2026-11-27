# 多帧窗口原型：5 帧滑窗 + 光流对齐 + 置信门控（2026-11-25/26 夜间）

目标：验证"多帧（5 帧）运动补偿累积 + 置信门控"能否把严重退化条件的指标推过
验收门槛（`Tier C = PSNR≥25 & SSIM≥0.90`）。本文记录实现、训练协议、两个条件的
实测结果，以及为什么它**没有**达到预期。

## 1. 实现

| 文件 | 作用 |
|---|---|
| `window_data.py` | 窗口数据集：目标帧 + 4 个接收邻居（t−2、t−1、t+1、t+2）+ 2 个 GOP Clean-Key；数组常驻内存，uint8 上传 GPU 后再归一化 |
| `window_models.py` | `WindowWarpNet`：目标编码一次，**所有参考共用一个参考编码器**，每个参考经共享 flow/offset head warp 到目标坐标，再按逐像素 softmax 门控加权融合 |
| `train_window.py` | 训练入口（与 `train.py` 同目标函数/优化器/验证协议，逐帧验证 PSNR） |
| `evaluate_window.py` | 全帧测试评测，指标与保真度报告完全一致（PSNR/RMSE/SSIM/MS-SSIM/梯度/高频/三口径） |
| `run_window_conditions.ps1` | 多条件训练+评测批处理（可断点续跑） |
| `summarize_window_results.py` | 汇总对照表 |

模型细节（2,639,184 参数）：

```text
Y_t → TargetEncoder ──────────────► f1, f2, f3   (1/1, 1/2, 1/4)
ref_k (k=1..6) → 共享 ReferenceEncoder → g3_k
                └→ 共享 FlowFeatureAlign(f3, g3_k) → warp_k
sim_k = mean_c(f3 * warp_k)                       (逐像素相似度)
logits = [sim_k] + 可学习 per-ref bias + MLP(meta)
w_k = softmax_k(logits)                            (逐像素置信门控)
memory = Σ_k w_k · warp_k
fused = MLP([f3, f3+memory]) → PyramidDecoder → X̂ = clamp(Y_t + Δ, 0, 1)
```

与既有 `warp` 的差别：参考从 2 个（前后 Clean-Key）扩到 6 个；门控从"前后两方向
标量 softmax"改为"逐像素多参考 softmax"；参考编码器共享。

训练协议：10,000 步、batch 16、crop 128（=160k 图像，与既有 10k 步单参考 run 的
图像预算一致）、AdamW + 恒定 lr 2e-4、AMP fp16、相同损失（Charbonnier + 0.1 梯度
+ 0.1 多尺度 + 0.05 不确定性）。

## 2. 结果（全帧 320×180，测试集 No-Key，2,430 帧）

| 条件 | 模型 | PSNR | SSIM | MS-SSIM | Tier C 通过率 | 相对 N0 | 相对 warp v2 | ΔSSIM vs warp v2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| −70 dB | N0 | 23.051 | 0.6590 | — | 0% | — | — | — |
| −70 dB | Warp v1（10k） | 23.913 | 0.7018 | — | 0% | +0.862 | — | — |
| −70 dB | Warp v2（20k） | 24.314 | 0.7239 | 0.9127 | 0.3% | +1.263 | — | — |
| −70 dB | **Window（10k）** | **24.425** | 0.7184 | **0.9153** | 0.0% | **+1.374** | **+0.112** | −0.0055 |
| −60 dB | N0 | 26.944 | 0.8109 | — | 0.1% | — | — | — |
| −60 dB | Warp v1（10k） | 26.898 | 0.8095 | — | — | −0.046 | −0.290 | −0.0100 |
| −60 dB | Warp v2（20k） | 27.188 | 0.8195 | 0.9567 | 0.2% | +0.244 | — | — |
| −60 dB | **Window（10k）** | 26.885 | 0.8081 | 0.9529 | 0.0% | **−0.059** | **−0.302** | −0.0115 |

逐帧配对（Window 10k − Warp v2 20k）：

| 条件 | ΔPSNR 均值 | 中位数 | ΔSSIM 均值 | 逐帧 PSNR 获益率 |
|---|---:|---:|---:|---:|
| −70 dB | +0.112 | +0.057 | −0.0055 | 53.3% |
| −60 dB | −0.302 | −0.313 | −0.0115 | 42.1% |

## 3. 结论：原型没有达到目标，且不够稳定

1. **−70 dB**：Window（10k）与 Warp v2（20k）基本打平（+0.11 dB PSNR，−0.006 SSIM），
   但相对**同预算**的 Warp v1（10k）有 +0.51 dB / +0.017 SSIM 的实质提升 —— 说明
   多帧融合改善了样本效率，但没有突破绝对水平。
2. **−60 dB**：Window 反而**低于 N0**（−0.06 dB）并明显低于 Warp v2（−0.30 dB）。
   即在参考本身更有价值的条件下，多帧版本没有兑现优势。
3. **两个条件都没有任何一帧达到 Tier C**，SSIM 仍是硬瓶颈。

## 4. 为什么没成功（可直接定位的原因）

1. **邻居是本帧同条件的"接收帧"，不是"修复帧"**。−70 dB 下接收邻居只有 14.9 dB，
   平均进去主要是加噪；门控学到的权重也证实了这一点——−60 dB 时模型把 65% 的
   权重给了 Clean-Key，只给近距离邻居 35%。
2. **门控是逐像素相似度 softmax，未做标定**。相似度用通道均值内积，量纲与噪声
   水平无关，无法表达"这个参考整体不可信"；缺 occlusion/validity 掩码与前后向
   流一致性检查。
3. **只为 1/4 尺度做了对齐与融合**（1/2 尺度未融合），单帧 warp 模型也是同样设计，
   因此没有额外的多尺度收益。
4. **只训了 10k 步**。单参考模型在 10k→20k 还能涨 0.4 dB，本原型没跑第二阶段的预算。

## 5. 下一步（按预期收益排序，均已在代码中留有接口）

1. **两遍推理：先用已训好的 Warp v2 修复邻居，再把"修复后的邻居"作为窗口输入。**
   −70 dB 下邻居质量会从 14.9 dB 提到 ~24.3 dB，这是最可能兑现多帧收益的改动；
   代价是训练时要预生成邻居（一次全训练集推理，约 1 小时）。
2. **把置信门控换成可标定的可靠性头**：输入（相似度、前后向流一致性、参考局部
   方差），输出每参考的标量+像素置信，并加遮挡惩罚。
3. **1/2 尺度也参与融合**，并在 loss 里加参考一致性约束。
4. **训练到 20k 步**并做一次种子复现。

## 6. 时间成本实测（回答"今晚能否做完所有训练测试"）

| 项 | 实测 |
|---|---|
| Window 模型单步（batch 16 / crop 128） | 0.39–0.45 s/step ≈ 36–41 img/s |
| 单条件 10k 步（160k 图像） | **68–78 分钟** |
| 全帧测试评测（2,430 帧） | 1–2 分钟 |
| 本次夜间实际完成 | 原型实现 + −70 dB + −60 dB（含评测与对照）≈ 2.5 小时 |

结论：**做不到"今晚跑完所有条件"**。8 个条件 × 1 次 10k 步 ≈ 9–10 小时，加上种子
复现与评测 ≥ 15 小时；可无人值守地用 `run_window_conditions.ps1` 跑，但一个晚上
只能覆盖 2–3 个条件。本次选择覆盖 −70（最难）与 −60（参考最有价值）两个条件，
以最小时间成本得到"该方向能否成立"的判断。

## 7. 复现

```powershell
$py = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe'

# 训练（-70 dB 为例；batch 16 / crop 128 / 10k 步）
& $py .\train_window.py --data-root 'data/metaiot_received_dataset' --condition=-70dB `
  --cache 'data/array_cache_severe' --steps 10000 --batch-size 16 --crop-size 128 `
  --lr 0.0002 --eval-every 1000 --seed 1234 --out '.\runs\window_neg70_v1'

# 全帧评测
& $py .\evaluate_window.py --data-root 'data/metaiot_received_dataset' --condition=-70dB `
  --cache 'data/array_cache_severe' --checkpoint 'runs/window_neg70_v1/best.pt' `
  --crop-size 0 --batch-size 8 --samples-out 'runs/window_neg70_v1/test_best.samples.jsonl' `
  --out 'runs/window_neg70_v1/test_best.json'

# 汇总对照
& $py .\summarize_window_results.py
```

结果文件：

```text
runs/window_neg70_v1/{config.json,metrics.jsonl,best.pt,last.pt,test_best.json,compare_vs_warp_v2.json}
runs/window_neg60_v1/{...同上...}
runs/window_2026_11_25/summary.json
```
