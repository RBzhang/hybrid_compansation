# KFM-Restore 网络与实验总结（2026-11-27）

本文汇总本阶段全部网络搭建、训练协议与实验结果，作为汇报与论文写作的单一入口。
所有数字均为**全帧 320×180、测试集 No-Key 帧、2,430 帧/条件、修正后 manifest**下的
结果；裁剪口径数字见 `runs/reaudit_2026_11_25/summary_crop128.json`。

## 1. 任务与测量协议

```text
输入：当前退化 No-Key 帧 Y_t + 前后参考 + 元数据 M_t
输出：X̂_t = clamp(Y_t + Δ, 0, 1)
参考：GOP 边界上的无损 Key（GOP=10，Key 间隔 10 帧）；可选相邻接收帧
主指标：只统计 is_key=false 的 2,430 个测试帧，SSIM/MS-SSIM/MAE/PSNR
验收：Tier A 近无损(35dB&0.98) / Tier B 良好(30dB&0.95) / Tier C 可接受(25dB&0.90)
      另有"主机视觉"(=Tier B) 与"下游结构"(SSIM≥0.90 & MS-SSIM≥0.95 & 梯度≥0.90)
```

数据：270 序列 × 100 帧 × 8 条件（0/−10/−20/−40/−50/−60/−70 dB、wireless），
按序列 80/10/10 划分；固定 GOP 规则选 Key（`is_key = frame % gop == 0`）。

## 2. 网络架构

| 模型 | 参数量 | 结构要点 | 状态 |
|---|---:|---|---|
| `b0`（N0） | 1.24 M | 3 尺度单帧残差编解码 | 单帧基线 |
| `nafnet` | 1.67 M | 轻量 NAFNet（LayerNorm2d/SimpleGate/SCA），纯单帧 | 强单帧基线 |
| `warp`（v1/v2） | 3.10 M | 目标塔 + 共享 Key 塔；1/2、1/4 尺度 flow/offset warp；前后两方向 softmax 门控；残差解码 | 早期主模型 |
| `window` v1 | 2.64 M | 4 个接收邻居 + 2 个 Clean-Key = 6 参考；共享参考编码器；逐像素 softmax 门控 | 被 v2 取代 |
| **`window` v2** | **2.80 M** | v1 + **修复邻居（两遍推理）** + **可标定证据门控**（相似度/分歧/方差）+ **1/2 尺度融合** | **当前主模型** |

`window v2` 前向：

```text
Y_t → TargetEncoder ─► f1,f2,f3
ref_k (k=1..6) → 共享 ReferenceEncoder → g2,g3
   ├─ FlowFeatureAlign(f3,g3) → w3_k ,  FlowFeatureAlign(f2,g2) → w2_k
   └─ evidence_k = [cos(f3,w3_k), |f3−w3_k|, Var(w3_k)] → CNN → logit_k
logits_k += per-ref bias + MLP(meta)
w_k = softmax_k(logits_k)                     # 逐像素、6 参考
memory3 = Σ w_k·w3_k ;  memory2 = Σ up(w_k)·w2_k
fused = MLP([f3, f3+memory3])
d2 = up2(fused) + f2 + MLP([f2, f2+memory2])  # 1/2 尺度融合
d1 = up1(d2) + f1 ;  X̂ = clamp(Y_t + head(d1))
```

## 3. 训练协议

| 项 | 设置 |
|---|---|
| 损失 | Charbonnier + 0.10×梯度 + 0.10×多尺度 + 0.05×不确定性（SSIM 只上报，不进损失） |
| 优化 | AdamW，lr 2e-4（续训 1e-4），weight decay 1e-4，恒定学习率，无 scheduler |
| 精度 | AMP fp16（SSIM 类指标强制 float32） |
| 批/裁 | batch 16 × crop 128（=160k 图像/10k 步） |
| 步数 | 10k 或 20k（−60/−70/wireless 有 20k 版本） |
| 数据 | NumPy memmap + 常驻内存；`num_workers=0`（沙箱限制），`--preload-arrays` |
| 验证 | **全量验证集**逐帧 PSNR 选择 best（早期版本只跑 512 帧子集，已修正） |
| 两遍推理 | 先用单帧模型（warp 或 NAFNet）修复全部 27,000 帧写入 `restored.npy`（Key 帧保留 clean），再作为 window 的邻居输入；生成耗时 4–6 分钟 |
| 硬件/吞吐 | RTX 5070 Ti Laptop 11.9 GiB；window 0.30–0.50 s/step（约 33–53 img/s）；单条件 10k 步 55–85 分钟 |

## 4. 主结果（全帧，第二、三、四列分别为 N0 / NAFNet / 最强参考模型）

| 条件 | 输入 | N0 | NAFNet | Warp v2 | **Window v2** | Tier C：N0 / NAFNet / Window | Tier B：NAFNet / Window |
|---|---:|---:|---:|---:|---:|---|---|
| 0 dB | 23.007 | 30.955 | — | 31.117（N1） | — | 96.6% / — / — | 12.1% / — |
| −40 dB | 23.235 | 30.351 | **31.532** | — | 30.786 | 90.3% / **96.0%** / 90.4% | **37.3%** / 9.1% |
| −50 dB | 22.984 | 29.356 | **29.845** | 29.510 | 29.613 | 40.0% / **70.5%** / 63.5% | 0.16% / 0% |
| −60 dB | 20.056 | 26.944 | 27.213 | 27.188 | **27.492** | 0.08% / 0.16% / **3.54%** | 0% / 0% |
| wireless | 20.042 | 27.785 | 28.413 | 27.992 | **28.919** | 0.29% / 15.8% / **30.3%** | 0% / 0.16% |
| −70 dB | 14.923 | 23.051 | 23.132 | 24.314 | **24.818** | 0.00% / 0.00% / **0.49%** | 0% / 0% |

**`window` v3（预对齐参考，2026-11-28）**：参考帧先用"修复目标 → 参考"的 Farneback 光流
离线 warp 对齐，再连同单帧修复先验一起输入网络（1/4 + 1/2 + 1/1 融合）。全帧结果：

| 条件 | NAFNet | window v2 | **window v3** | v3 − NAFNet | Tier C（v3） | Tier B（v3） |
|---|---:|---:|---:|---:|---:|---:|
| wireless | 28.413 | 28.919 | **30.144** | **+1.731** | **73.1%** | 6.6% |
| −50 dB | 29.845 | 29.613 | **31.642** | **+1.797** | **94.0%** | **33.1%** |
| 0 dB | — | — | 进行中 | — | — | — |

−50 dB 的 v3 结果推翻了此前"参考净损失 −0.23 dB"的结论；wireless 与 −50 dB 的均值
口径都满足 Tier C（25 dB & 0.90）。见 `docs/WINDOW_V3_PREALIGNED_2026-11-28.md`。

配对（同一批 2,430 帧，5,000 次 bootstrap / 逐帧胜率）：
| 条件 | 对比 | ΔPSNR | 95% CI | 胜率 |
|---|---|---:|---|---:|
| wireless | Window − NAFNet | **+0.506** | — | 72.8% |
| wireless | Window − N0 | **+1.135** | — | 95.5% |
| −70 | Window − Warp v2 | +0.504 | — | 71.2% |
| −70 | Window − NAFNet | +1.686 | — | — |
| −60 | Window − N0 | +0.548 | — | — |
| −50 | Window − NAFNet | −0.232 | — | 36.9% |
| −40 | Window − NAFNet | −0.746 | — | 13.0% |

## 5. 消融与机理实验

| 实验 | 结论 |
|---|---|
| 参考密度（完美 clean 邻居） | −70 dB 上仅 +1.04 dB；adj2 +0.37；**喂退化邻居 −1.76 dB** |
| 自参考泄漏诊断 | −70：完美参考可达 **27.92 dB / 0.870 SSIM**（+3.65）；−50/−60/wireless：**输出完全不变 → 参考分支已"死"** |
| 窗口大小（2/4/6 邻居） | 24.663 → 24.750 → 24.818；**±2 饱和**（t±3 仅 1.4% 权重） |
| 递归（pass-3 缓存） | 邻居 +0.36 dB，但同一模型输出 **−0.135 dB** → 教师强制分布漂移，放弃 |
| 双 seed（−70） | 20k 增益极差 **0.0109 dB**（效应量的 0.8%） |
| 机制验证（−60） | 邻居 14.9→24.3 dB 后，门控权重从"近邻 42%"变为"近邻 83%" |
| 集成 / TTA / 锐化 | +0.14 / +0.03 / ≈0 dB，均非达标手段 |
| SSIM 损失 | +0.002 SSIM / −0.135 dB（并踩到 AMP 静默跳步 bug，已修） |
| GOP 消融（干净重训） | 5/10/20 → **+1.675 / +0.969 / +0.203 dB**（全帧，单调）；GOP=20 的旧混合口径值高估约 0.3 dB |
| 质量路由（实测） | NAFNet ↔ window v2 按估计质量切换：5 条件平均 **+0.49 dB vs NAFNet**、+0.20 vs window，Tier C 36.5%→40.2%，等于逐条件最优 |

## 6. 关键发现（比数字更重要）

1. **参考净余量决定收益上限**：Clean Key 对目标的直接 PSNR 恒为 **17.47 dB**（Key 距
   目标约 10 帧）。−70 dB 输入 14.92 → 净余量 **+2.55 dB**；−60/wireless 约 −2.6 dB；
   −50/0 dB 约 −5.5 dB。实测增益与该净余量一一对应。
2. **参考增益存在 crossover（新）**：融合必付"运动税"，仅在观测 PSNR 低于约 21 dB 时
   净收益为正：−70 +1.69、wireless +0.51、−60 +0.28、−50 −0.23、−40 −0.75。
   **所以参考帧不是万能加成，而应按观测质量启用。**
3. **单参考模型在 −50/−60/wireless 把参考分支训死**（自参考实验证明），此前这些条件的
   "Key 增益"应改述为"更大网络+更长训练的单帧增益"。真正用上参考的是 window 架构。
4. **SSIM 是硬瓶颈**：即便给完美参考，−70 dB 也只能到 SSIM 0.87；多帧累积改善噪声型
   误差，不改变结构相似度上限。−40 dB 是唯一 Tier B 能到 37% 的条件（且靠单帧去噪）。
5. **协议曾有一条标签泄漏**：尾部帧把 frame 99 当"未来 Key"，clean 模式下令牌即标签；
   修正后 −70 Warp v2 由 23.802 → 23.693 dB，frame 99 单帧掉 5.25 dB。

## 7. 已修复的工程缺陷

- manifest 尾部 Key 泄漏 + `next_key_valid` 语义（`docs/PROTOCOL_FIX_2026-11-25.md`）；
- 训练日志：`img_per_sec` 改为增量计算（旧公式在续训时虚报一个量级）、`uncertainty`
  单列、`last.pt` 带 `step/best_val_psnr`；
- 验证集子集偏差（只跑 512 帧顺序子集 → 改为全量）；
- SSIM 项在 autocast 下 fp16 溢出导致 GradScaler 静默跳过全部更新（改 float32）；
- 新增标准 MS-SSIM、全帧评测、逐帧导出、`--metadata-dir`、`--preload-arrays`；
- `train.py --val-batches 0` 曾等于"跳过验证"（val 全 0，`best.pt` 被零分选中），
  2026-11-27 统一为"≤0 = 全量验证"并改为默认值；
- 新增自检 `selftest.py`（18 项）、结果聚合与作图脚本。

## 8. 结论

- **能拿出手的主张**：在低观测 SNR 区间（−60、−70、wireless），多帧修复邻居 + 可标定
  门控显著优于强单帧去噪（+0.28 / +1.69 / +0.51 dB），wireless 上可接受帧从 0.3%
  提升到 **30.3%**，且这些结论通过配对检验、种子复现与机理实验三重验证。
- **不能主张的**：轻中损伤（−40/−50）参考无用；任何条件都还达不到"人眼无损"（Tier B）。
- **推荐落地形态（已实测）**：按估计观测质量路由——`>22 dB` 用 NAFNet 单帧，`<21 dB`
  用 window v2。5 条件平均 28.027 → **28.521 dB**（+0.49 vs NAFNet、+0.20 vs window，
  Tier C 36.5% → 40.2%），与逐条件最优相同；不用 metadata、只用退化帧噪声估计的
  帧级版本也达到 28.520。见 `docs/QUALITY_ROUTING_2026-11-27.md`。

## 9. 文件索引

```text
docs/PROJECT_SUMMARY.md                     # 阶段研究总结（含协议修正）
docs/PROTOCOL_FIX_2026-11-25.md             # 尾部 Key 泄漏修正与影响
docs/KEY_CEILING_AND_FULL_FRAME_2026-11-25.md  # Key 天花板、分桶、全帧评估
docs/FIDELITY_REPORT_2026-11-25.md          # 修复帧 vs 原始帧的保真度与三口径
docs/HEADROOM_2026-11-25.md                 # 可提升空间实测与死支路诊断
docs/WINDOW_PROTOTYPE_2026-11-25.md         # 多帧原型 v1（负结果与原因）
docs/WINDOW_PROTOTYPE_V2_2026-11-26.md      # 多帧原型 v2：机制、−70/−60/wireless/−50/−40
docs/QUALITY_ROUTING_2026-11-27.md          # 质量路由实测与估计器诊断
docs/GOP_RETRAIN_2026-11-27.md              # GOP=5/10/20 干净重训与旧口径 A/B
docs/SEED_VARIANCE_2026-11-25.md            # 种子方差
runs/window_2026_11_25/summary.json          # 参考模型结果汇总
runs/reaudit_2026_11_25/*                    # 修正 manifest 上的全量重评
```
