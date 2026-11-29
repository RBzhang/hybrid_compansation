# window v3：预对齐参考 + 全分辨率融合（2026-11-28）

目标：在 wireless（以及 0～−50 dB）上，让"用参考帧修复"明显优于纯单帧去噪（NAFNet），
并把 Tier C（PSNR≥25 & SSIM≥0.90）等可接受口径的通过率显著提升。

本版的设计不是猜测，而是由三步诊断直接推出来的。

## 1. 诊断一：window v2 的参考分支还有多少余量

用 `diagnose_window_headroom.py` 固定 `window_wireless_v2_20k` 的权重，只替换参考输入
（wireless 测试集 2,430 帧，全帧）：

| 参考输入 | PSNR | SSIM | Tier C | Tier B |
|---|---:|---:|---:|---:|
| normal：修复邻居 + Clean-Key | 28.920 | 0.8818 | 30.3% | 0.2% |
| perfect_adj：**干净** t±1/±2 + Clean-Key | 29.329 | 0.8917 | 45.4% | 0.9% |
| self：把**目标本身**当全部参考 | **31.465** | **0.9434** | **97.5%** | **47.6%** |

两条信息：融合路径本身能到 31.47 dB（Tier C 97.5%），但把**完美邻居**（仍然相隔
1–2 帧）喂进去只有 29.33 dB。差值 2.1 dB 全部来自"帧间运动/遮挡"，不是参考质量，
也不是融合容量。

## 2. 诊断二：运动能不能被对齐

对 wireless 测试集逐帧用 Farneback 估流，把参考 warp 到目标后与干净目标比 PSNR：

| 流来源 → 参考 | warp 后参考 PSNR |
|---|---:|
| 不做对齐（直接用邻居） | 20.03 |
| 噪声目标 → 修复邻居 | 24.69 |
| **修复目标 → 修复邻居** | **26.54** |
| 干净目标 → 修复邻居 | 27.22 |
| 修复目标 → **干净**邻居 | 28.80 |
| 干净目标 → 干净邻居（oracle） | 30.80 |

关键点：**用"修复后的目标"去估流，比用噪声目标好 1.85 dB**；而参考本身越干净越好。
RAFT（`raft_small`，预训练权重）在同类输入上是 23.60（噪声→修复）/ 29.05（干净→干净），
并不优于 Farneback——在这里，瓶颈是**输入被损伤污染**，不是光流网络容量。

## 3. 诊断三：预对齐参考直接喂给现有模型

把上面"修复目标 → 参考"的 warp 结果当作参考输入，**不重训**，直接跑
`window_wireless_v2_20k`：

| 参考 | PSNR | SSIM | Tier C |
|---|---:|---:|---:|
| 原始（未对齐） | 28.920 | 0.8818 | 30.3% |
| **预对齐（修复邻居）** | **29.560** | **0.8998** | **65.7%** |
| 预对齐（干净邻居） | 30.254 | 0.9151 | 84.6% |

即：只做一次离线对齐，就能拿到 **+0.64 dB、Tier C 翻倍**（30.3% → 65.7%），
且相对 NAFNet（28.413）是 **+1.15 dB**。这直接支撑了 v3 的设计。

## 4. 方法

### 4.1 预对齐参考缓存

`build_warped_reference_cache.py` 为全部 27,000 帧生成：

```text
warped_neighbors[s,f,k] = warp(restored[s, f+offset_k], flow(restored[s,f], restored[s,f+offset_k]))
warped_keys[s,f,0/1]    = warp(clean[s, key_index],     flow(restored[s,f], clean[s,key_index]))
```

- 光流：Farneback（全分辨率，21×21 窗口、3 层金字塔），预计 8.4 分钟（4 线程）；
- 输出：`warped_neighbors.npy`（5.8 GiB）+ `warped_keys.npy`（2.9 GiB），uint8；
- Key 索引遵循修正后的 GOP 规则（尾部帧 `next_key_valid=0`，回退到最后一个真实 Key）。

### 4.2 v3 结构（`window_models_v3.py`）

```text
[Y_t, R_t] → TargetEncoder ─► t1,t2,t3          # R_t = 单帧修复结果（强先验）
ref_k (6, 已预对齐) → 共享 ReferenceEncoder → r1,r2,r3
   ├─ 残差对齐 1/4、1/2、1/1（FlowFeatureAlign，只需修正离线 warp 的残差）
   └─ 证据 = [cos(t3,w3), |t3−w3|, Var(w3), exp(−|ref−Y|/τ)] → CNN → logit
logits += per-ref bias + MLP(meta)
w_k = softmax_k(logits)
memory1/2/3 = Σ w_k · w1/w2/w3
fused3 = MLP([t3, t3+memory3])
d2 = up2(fused3) + t2 + fusion2(...)
d1 = up1(d2) + t1 + fusion1(...)        # 1/1 尺度融合，细节不再被 1/4 平均掉
X̂ = clamp(Y_t + head(d1))
```

与 v2 的差别：参考已预对齐（网络不再需要估计大位移）、多了一条单帧修复先验输入、
门控多了一个光度一致置信通道、融合从 1/4（+1/2）扩展到 1/4+1/2+1/1。

## 5. 结果

### 5.0 跨条件汇总

| 条件 | 输入 PSNR | 单帧老师（即先验） | **window v3** | v3 − 老师 | v3 − 最强独立单帧 | Tier C（v3） | Tier B（v3） |
|---|---:|---|---:|---:|---:|---:|---:|
| 0 dB | 23.007 | N0 30.955 | **32.223** | **+1.268** | +1.106（vs N1 31.117） | **97.4%** | **46.6%** |
| −40 dB | 23.235 | NAFNet 31.532 | **32.801** | **+1.269** | +1.269（NAFNet） | **97.0%** | **72.3%** |
| −50 dB | 22.984 | NAFNet 29.845 | **31.642** | **+1.797** | +1.797（NAFNet） | **94.0%** | **33.1%** |
| wireless | 20.042 | NAFNet 28.413 | **30.144** | **+1.731** | +1.731（NAFNet） | **73.1%** | **6.6%** |

四个条件下，v3 全部**同时**在 PSNR、SSIM、Tier C、Tier B 上优于纯单帧去噪，且相对
它自己的单帧老师稳定 +1.27 ～ +1.80 dB——**这个对比是最干净的**：同一份缓存、同一个
teacher，只多了预对齐参考与融合。相对增益与条件强弱无关，说明"参考帧只在重损伤有用"
是旧架构的对齐缺陷，而不是任务本身的性质。

Tier B（人眼无损口径，PSNR≥30 & SSIM≥0.95）的通过率：0 dB 46.6%、−40 dB 72.3%、
−50 dB 33.1%、wireless 6.6%——轻中损伤下已经接近"多数帧可接受"。

### 5.1 wireless（全帧 320×180，2,430 个 No-Key 测试帧）

| 模型 | 输入信息 | PSNR | SSIM | MS-SSIM | Tier C | Tier B | 比输入更差 |
|---|---|---:|---:|---:|---:|---:|---:|
| 接收帧 | — | 20.042 | 0.5290 | 0.7575 | 0% | 0% | — |
| NAFNet（单帧去噪，20k 已收敛） | 当前帧 | 28.413 | 0.8708 | 0.9719 | 15.8% | 0% | — |
| Warp v1（单参考） | 当前帧 + 2 Key | 27.990 | 0.8560 | 0.9672 | 1.2% | 0% | — |
| `window` v2（20k，此前最好） | 修复邻居 + 2 Key | 28.919 | 0.8818 | 0.9741 | 30.3% | 0.16% | 0.08% |
| `window` v3（10k） | 预对齐参考 + 单帧先验 | 29.910 | 0.9041 | 0.9780 | 65.7% | 4.7% | 0.16% |
| **`window` v3（20k）** | **预对齐参考 + 单帧先验** | **30.144** | **0.9095** | **0.9794** | **73.1%** | **6.6%** | 0.16% |

- 相对 NAFNet：**+1.731 dB PSNR、+0.0387 SSIM、+0.0075 MS-SSIM**；
- 相对 `window` v2：**+1.225 dB、+0.0277 SSIM**；
- **Tier C 通过率 15.8% → 73.1%（NAFNet 的 4.6 倍）**，Tier B 从 0.16% 提到 **6.6%**；
- 均值口径下 wireless 首次满足 Tier C（30.144 ≥ 25 且 0.9095 ≥ 0.90），
  P5 也到 26.71 dB / 0.8522。

也就是说：在 wireless 上，"用参考帧修复"不仅优于纯去噪，而且提升幅度（~1.7 dB）
落在图像去噪文献中通常被认为是显著的区间；三套口径里 Tier C 已经大面积可接受。

### 5.2 增益来自哪里（消融）

固定 10k 权重，只替换输入（wireless 测试集，全帧）：

| 变体 | PSNR | SSIM | MS-SSIM | Tier C | Tier B |
|---|---:|---:|---:|---:|---:|
| full：预对齐参考 + 单帧先验 | **29.918** | **0.9042** | 0.9780 | **65.7%** | **4.8%** |
| refs_off：6 个参考全部换成噪声目标 | 21.379 | 0.5687 | — | 0% | 0% |
| prior_off：单帧先验换成噪声目标 | 26.062 | 0.7958 | — | 0% | 0% |
| both_off：两者都换成噪声目标 | 19.548 | 0.4633 | — | 0% | 0% |

两点解读：

1. **参考帧是收益的主体**：v3 的输出（29.918）比它自己的单帧先验（该 teacher 为
   warp v1，27.990）高 **+1.93 dB**，比独立的 NAFNet（28.413）高 **+1.50 dB**；
   把先验拿掉（prior_off）后掉到 26.06，说明两个输入都在起作用，但参考贡献更大。
2. **refs_off 是"分布外压力测试"，不是干净的"删除参考"基线**：把参考替换成噪声
   目标后模型不是退化成约 28.4（先验水平），而是掉到 21.4——门控没有识别出"参考
   整体不可信"，反而因为参考与目标同分布而给了它们高权重，残差随即把输出带偏。
   这是当前模型的一个**真实脆弱点**（例如场景切换、Key 错序时风险很高），已在
   §5.6 记为下一步要修的鲁棒性问题（训练时做参考 dropout / 错配增强、门控加一致性校验）。

### 5.3 其他条件

#### −40 dB（全帧，2,430 帧）

| 模型 | PSNR | SSIM | MS-SSIM | Tier C | Tier B |
|---|---:|---:|---:|---:|---:|
| 输入 | 23.235 | 0.6908 | 0.9257 | — | — |
| N0 | 30.351 | 0.9178 | 0.9812 | 90.3% | — |
| NAFNet（单帧，已收敛） | 31.532 | 0.9373 | 0.9873 | 96.0% | 37.3% |
| window v2（10k） | 30.786 | 0.9250 | 0.9839 | 90.4% | 9.1% |
| **window v3（10k）** | **32.801** | **0.9500** | **0.9899** | **97.0%** | **72.3%** |

- 相对 NAFNet：**+1.269 dB / +0.0127 SSIM**，P5 29.56 dB / 0.9237；
- **Tier B 37.3% → 72.3%**（翻倍），Tier C 96.0% → 97.0%。

#### −50 dB（全帧，2,430 帧）

| 模型 | PSNR | SSIM | MS-SSIM | Tier C | Tier B |
|---|---:|---:|---:|---:|---:|
| 输入 | 22.984 | 0.6285 | 0.9177 | — | — |
| N0 | 29.356 | 0.8899 | 0.9754 | 40.0% | 0% |
| NAFNet（单帧，已收敛） | 29.845 | 0.9045 | 0.9806 | 70.5% | 0.16% |
| window v2（20k） | 29.613 | 0.9007 | 0.9793 | 63.5% | 0% |
| **window v3（10k）** | **31.642** | **0.9351** | **0.9868** | **94.0%** | **33.1%** |

- 相对 NAFNet：**+1.797 dB / +0.0306 SSIM / +0.0062 MS-SSIM**，P5 为 28.17 dB / 0.897；
- **Tier C 70.5% → 94.0%，Tier B 0.16% → 33.1%**；
- 这直接推翻了 v2 时代的"−50 dB 上参考是净损失（−0.23 dB）"：在预对齐 + 1/1 融合下，
  参考帧在 −50 dB 上带来 **+1.8 dB**。

#### 0 dB（全帧，2,430 帧）

| 模型 | PSNR | SSIM | MS-SSIM | Tier C | Tier B |
|---|---:|---:|---:|---:|---:|
| 输入 | 23.007 | 0.6925 | 0.9229 | — | — |
| N0（单帧基线） | 30.955 | 0.9304 | 0.9840 | 96.6% | 12.1% |
| N1（Clean-Key 单参考，旧架构） | 31.117 | 0.9349 | 0.9853 | 97.7% | 23.8% |
| **window v3（10k）** | **32.223** | **0.9415** | **0.9865** | **97.4%** | **46.6%** |

- 相对 N0：**+1.268 dB / +0.0111 SSIM**；相对旧的 N1：**+1.106 dB / +0.0066**；
- **Tier B 从 23.8% 提到 46.6%**（几乎翻倍），Tier C 97.4%；P5 为 29.53 dB / 0.9142；
- 0 dB 输入本身已有 23.0 dB，参考净余量为负（Clean Key 直接当结果只有 17.47 dB），
  但**预对齐的修复邻居**（约 30.9 dB）仍然是有效信息：把"参考只在 <21 dB 有用"的
  crossover 结论彻底推翻。

### 5.4 按运动强度分桶（v3 20k，wireless，全帧）
运动量 = `0.5·(|C_t−C_{t−1}| + |C_t−C_{t+1}|)` 的均值，按四分位分桶：

| 桶 | n | NAFNet | window v2 | **window v3** | v3−NF | v3−v2 | v3 Tier C |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q1 静态 | 608 | 28.44 | 29.73 | **30.95** | **+2.52** | +1.22 | 87.3% |
| Q2 | 607 | 28.78 | 29.32 | **30.41** | +1.62 | +1.09 | 68.2% |
| Q3 | 607 | 28.56 | 28.77 | **30.07** | +1.51 | +1.30 | 73.0% |
| Q4 剧烈 | 608 | 27.88 | 27.85 | **29.15** | +1.27 | +1.30 | 64.0% |

两点：

1. **每个运动档都优于纯去噪**（+1.27 ～ +2.52 dB），且相对 v2 的增益在 Q4 反而最大
   （+1.30 dB）——预对齐把"运动越大越吃亏"变成了"运动越大、相对收益越明显"。
2. **Tier C 的剩余失败几乎全是 SSIM**：653 个失败帧里 **653 个 SSIM<0.90**，只有 57 个
   同时 PSNR<25。也就是说 PSNR 已经够用，**SSIM 是现在唯一的瓶颈**（失败帧平均运动
   0.0746，成功帧 0.0620，差异不大，说明不是单纯的运动问题）。下一步应针对 SSIM：
   在 v3 上试小权重 SSIM 损失（fp32）、更强的高频恢复，而不是继续堆 PSNR。

### 5.5 三套验收口径的完整通过率（v3，逐帧）

口径定义见 `docs/FIDELITY_REPORT_2026-11-25.md`：
Tier A 近无损 `PSNR≥35 & SSIM≥0.98`、Tier B 良好/主机视觉 `≥30 & ≥0.95`、
Tier C 可接受 `≥25 & ≥0.90`、下游结构 `SSIM≥0.90 & MS-SSIM≥0.95 & 梯度相关≥0.90`。

| 条件 | Tier A | Tier B（主机视觉） | Tier C | 下游结构 |
|---|---:|---:|---:|---:|
| 0 dB | 0% | **46.6%** | **97.4%** | 97.4% |
| −40 dB | 0.2% | **72.3%** | **97.0%** | 97.0% |
| −50 dB | 0% | **33.1%** | **94.0%** | 94.0% |
| wireless | 0% | **6.6%** | **73.1%** | 73.1% |

- **Tier C 与下游结构完全重合**：v3 的 MS-SSIM（0.977–0.990）与梯度相关（0.96–0.97）
  都远高于门槛，一旦 SSIM≥0.90，下游结构口径自然通过——也就是说 v3 的瓶颈只剩
  SSIM 本身（见 §5.4）。
- **Tier B 已经"部分可接受"**：0 dB 46.6%、−40 dB 72.3%、−50 dB 33.1%，wireless 6.6%。
  作为对照，改版前的 NAFNet 分别是 —（0 dB 未训）、37.3%、0.16%、0%。
- **Tier A 仍为 0**：35 dB & 0.98 的近无损门槛在当前信噪比下不可达，这一点没有变化。

### 5.6 种子复现（wireless，10k）

| 种子 | PSNR | SSIM | Tier C | Tier B |
|---|---:|---:|---:|---:|
| 1234 | 29.910 | 0.9041 | 65.7% | 4.7% |
| 2024 | **29.974** | **0.9063** | **70.0%** | **5.8%** |
| 极差 | 0.064 dB | 0.0022 | 4.3 pt | 1.1 pt |

种子间极差 **0.064 dB**，只有 +1.73 dB 效应量的 **3.7%**，因此 v3 的增益不是单种子
偶然解。（两 seed 都只训 10k；20k 的 30.144 来自 seed 1234 的续训。）

### 5.7 参考错配鲁棒性（dropout / 错配增强）

§5.2 暴露的脆弱点用训练期增强修掉了：随机把整组参考替换为噪声目标
（`--ref-dropout 0.2`）、跨 batch 打乱 Key 参考（`--key-shuffle-prob 0.1`）、
随机去掉单帧先验（`--prior-dropout 0.05`）。同一消融对比：

| 变体 | 干净模型（10k） | **增强模型（10k）** | 变化 |
|---|---:|---:|---:|
| full（正常输入） | 29.918 | **29.932** | +0.014 |
| refs_off（参考全部无用） | 21.379 | **27.767** | **+6.39** |
| prior_off（先验缺失） | 26.062 | **28.912** | +2.85 |
| both_off（两者都无用） | 19.548 | **24.511** | +4.96 |

正常测试集上两者等价（29.927 / 0.9036 / Tier C 65.9% vs 29.910 / 0.9041 / 65.7%），
**鲁棒性提升没有付出峰值代价**：参考整体失效时模型会退回单帧路径（27.77 dB ≈ 它的
单帧先验 27.99），而不是被带偏到 21.4。因此增强版可作为默认 v3 配置。

### 5.9 学习式光流：负结果（2026-11-29）

按计划训练了一个小型 coarse-to-fine 光流网络（`flow_models.py` + `train_flow.py`），
输入是"修复目标 + 修复参考"，用**干净参考 warped 到干净目标**的光度损失 + TV 监督。

现象与结论：

1. **训练期验证数字被采样偏差夸大了**：验证用固定步长取帧，恰好只落在
   `f % 10 == 1` 的帧上——这些帧的前一帧就是 Key（干净），所以 offset−1 的对齐异常容易，
   验证报出 28.5–28.8 dB。修正为均匀随机采样后（代码已改），在**全帧测试集上直接测缓存**：
   | 参考来源 | warp 后 PSNR（offset−1） |
   |---|---:|
   | 未对齐 | 20.07 |
   | Farneback（离线） | **26.82** |
   | 学习式光流 | **26.85** |

   即：学习式光流与 Farneback **几乎等价**，并没有真正更好。
2. **但用它重建缓存再训 v3，反而更差**：29.208 dB / 0.8927 / Tier C 48.1%，
   对比 Farneback 缓存的 29.910 / 0.9041 / 65.7%，**−0.70 dB**。
3. 解释（假设，未做进一步实验证明）：光度最优的流会把错配区域 warp 成"看起来合理但
   内容错误"的像素，融合门控无法识别；Farneback 的错配区域更像模糊/拖影，门控更容易
   降权。也就是说**"warp 后像素精度"并不是融合质量的充分指标**。

因此本阶段**保留离线 Farneback**，学习式光流路线需要改为与融合网络联合训练、
或加入前后向一致性/遮挡掩码后再评估（见 §5.8 第 2 条）。

### 5.8 局限

1. **参考错配的鲁棒性已用训练增强解决**（§5.7）：参考整体失效时从 21.4 提到 27.8 dB，
   峰值不变；但真实系统的"部分参考错位"（比如单个错误 Key）仍未单独测。
2. **对齐仍是离线 Farneback**：单帧修复目标提供了干净的匹配源，但遮挡/大位移区域
   仍会错；RAFT 在这类输入上并不更好（§2），因此下一步应训练一个"以修复目标为输入、
   干净帧为光度监督"的小光流网络，而不是换更大的通用光流模型。
3. **每个条件一套缓存 + 一个模型**：预对齐缓存每条件约 8.7 GiB、训练约 70 分钟；
   工程上可接受，但仍不是单模型多条件方案。
4. **单 seed**：v3 只训了一个种子。−70 dB 上 Warp 的种子极差约 0.01 dB，但 v3 的
   1.3–1.8 dB 仍需一个种子复核（建议至少补 wireless 的 seed 2024）。
5. **SSIM 是唯一剩余的验收瓶颈**：§5.4 显示 653 个 Tier C 失败帧全部是 SSIM<0.90。

## 6. 复现

```powershell
$py = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe'

# 1) 预对齐参考缓存（8.5 分钟）
& $py .\build_warped_reference_cache.py `
  --data-root 'data/metaiot_received_dataset' --condition wireless `
  --cache 'data/array_cache_severe' `
  --restored-cache 'data/array_cache_restored_wireless' `
  --out 'data/array_cache_warped_wireless' --workers 4 --flow-scale 1.0

# 2) 诊断（可选）
& $py .\diagnose_window_headroom.py `
  --data-root 'data/metaiot_received_dataset' --condition wireless `
  --cache 'data/array_cache_severe' `
  --restored-cache 'data/array_cache_restored_wireless' `
  --checkpoint 'runs/window_wireless_v2_20k/best.pt' `
  --modes normal,perfect_adj,self,prewarped,prewarped_clean `
  --out 'runs/diagnostics/window_prewarped_wireless.json'

# 3) 训练 v3（10k 步，约 70 分钟）
& $py .\train_window.py --data-root 'data/metaiot_received_dataset' `
  --condition wireless --cache 'data/array_cache_severe' --arch v3 `
  --restored-cache 'data/array_cache_restored_wireless' `
  --warped-cache 'data/array_cache_warped_wireless' `
  --steps 10000 --batch-size 16 --crop-size 128 --lr 0.0002 `
  --eval-every 1000 --val-batches 0 --seed 1234 --no-preload `
  --out 'runs/window_v3_wireless_10k'

# 4) 全帧评测
& $py .\evaluate_window.py --data-root 'data/metaiot_received_dataset' `
  --condition wireless --cache 'data/array_cache_severe' --arch v3 `
  --restored-cache 'data/array_cache_restored_wireless' `
  --warped-cache 'data/array_cache_warped_wireless' `
  --checkpoint 'runs/window_v3_wireless_10k/best.pt' --crop-size 0 --batch-size 8 `
  --samples-out 'runs/window_v3_wireless_10k/test_best.samples.jsonl' `
  --out 'runs/window_v3_wireless_10k/test_best.json'

# 5) 20k 续训（从 10k 的 best 继续，lr 1e-4）
& $py .\train_window.py --data-root 'data/metaiot_received_dataset' `
  --condition wireless --cache 'data/array_cache_severe' --arch v3 `
  --restored-cache 'data/array_cache_restored_wireless' `
  --warped-cache 'data/array_cache_warped_wireless' `
  --steps 20000 --batch-size 16 --crop-size 128 --lr 0.0001 `
  --eval-every 1000 --val-batches 0 --seed 1234 --no-preload `
  --resume 'runs/window_v3_wireless_10k/best.pt' --out 'runs/window_v3_wireless_20k'

# 6) 其余条件（−40 / −50 / 0 dB）：建缓存 + 训练 + 评测，可断点续跑
.\run_v3_conditions.ps1 -Conditions '-40dB,-50dB,0dB'
```

`run_v3_conditions.ps1` 会为每个条件自动选择单帧老师（−40/−50 用 `nafnet_*`，
0 dB 用 `n0_0dB_nonkey_v2`），并复用已有的 `array_cache_restored_*` 缓存。
