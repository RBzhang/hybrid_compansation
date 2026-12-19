# 2026-12-19 弱数字参考下的可靠性感知融合与双向恢复（feat/analog-v3）

任务书：[`docs/ROBUST_REFERENCE_FUSION_RESTORATION_TASKS_20261219.md`](../../docs/ROBUST_REFERENCE_FUSION_RESTORATION_TASKS_20261219.md)。
执行起点：`2576f68952f07cc53bd9be8d2492c3373b373b84`（远端拉取后的基线）。实现、结果、表和图与本报告同一提交；实际执行代码为该提交的工作树（脚本与命令见 [`configs/commands.md`](configs/commands.md)）。
主条件：模拟 `att_r300_a090`（300 kSPS、A=90 dB）+ 真实数字 `digital_3Mbps_90dB`（3 Mbps、A=90 dB），L=10。测试场景严格为 243–269（27 场景×100 帧=2,700 个共同时刻）。
新缓存只写入 `data/robust_reference_20261219/`；未覆盖旧权重、旧缓存、旧结果或原始数据。

## 0. 完成状态与结论摘要

| 项 | 状态 | 证据 |
|---|---|---|
| P0 共同协议、显式 K/A mask、严格有向 loader | **pass** | `audit/availability_mask.csv.gz`、`audit/slot_audit.csv.gz`、`audit/tests_output.txt` T1–T6/T13 |
| S0 独立 smoke + val 校准 + baseline regression | **pass** | `smoke/summary.json`、`configs/val_calibration.json`；smoke 与正式前两场景逐值一致 |
| S1 3 Mbps/90、L=10：F0–F3、F-oracle、B0–B3、H0–H6、I0 | **pass** | `per_frame.csv.gz`（291,600 行）、`full_video.csv`、`paired_ci.csv` |
| S2 3 Mbps L5/20 + 1/2/4 Mbps L10 压力与泛化 | **pass（P0 固定/val 冻结配置）** | 6 配置×18 臂；`full_video.csv`、`paired_ci.csv`、`common_targets.csv` |
| D0–D3 参考槽消融 | **pass（含负结果）** | `restoration_ablation.csv`、`configs/val_calibration.json` |
| 防泄漏/回归自动验收 | **pass（14/14）** | `audit/tests_output.txt`、`audit/tests_summary.json` |
| 主 SFP 评测统一 FP32、干净 GT、无事后修正 | **pass** | `robust_reference_build.py sfp`；B1 由新 FP32 输出直接计分 |
| 上一轮 T8 哈希比较错误 | **已修复并复跑 12/12** | `real_digital_tests.py`；`runs/real_digital_reference_20261218/audit/tests.log` |
| P1 轻量门控训练、F4 像素/patch gate、学习式参考恢复器 | **deferred** | 本轮 P0 结果不足以要求新网络；F3 是 val-only 线性岭门控，不冒称全量训练 |
| causal-only、PRAF训练退化感知、新采集 | **deferred** | 保留双向协议结果；不声称实时/零延迟或已统一传输资源 |
| 85 dB 数字/85 dB 模拟组合 | **未做** | 没有 85 dB 模拟条件；不替代、不伪造 |

**最重要结论：**

1. **任务书纠正的“原 PRAF 仍会逐帧伤画质”得到确认。** 新严格重建的主条件 H0 与 B1 新 FP32 逐帧比较，A 非参考目标中 **225/2,430（9.26%）** 帧比 SFP 差（任务书旧 dump 数到223；差2帧来自严格重建/数值口径）；PSNR 增幅均值 +1.254 dB，但最差 −2.590 dB、第5百分位 −0.514 dB。原报告“从未低于 SFP”不成立。
2. **输出层可靠性融合 H1/F3 有正结果。** 完整视频 pooled PSNR 21.936→**22.405 dB**（**+0.4685 [ +0.4032, +0.5446 ]**），A 非参考 **22.944→23.616 dB（+0.6717 [ +0.5645, +0.8021 ]）**；非参考负增益帧比例 9.26%→**0%**，SSIM +0.03820 [ +0.03065, +0.04576 ]。它超过 val 选的固定 alpha=.75（+0.0652 dB），距 per-pixel oracle alpha 上界仅 0.0192 dB。
3. **数字-only 3×3 中值去噪是强基线，在六个配置中的五个（3M 三档 L、2M、4M）是最佳部署臂；1M 则由原数字 B2 最高。** 主条件完整视频 17.361→**26.002 dB**、SSIM 0.3695→**0.8110**。H4 联合恢复 24.872 dB/0.7613，虽比 H0 +2.9356 dB，但仍**显著低于 B3 纯数字中值 1.1296 dB [0.8629,1.4064]**；2 Mbps 和 L5/20 同样由 B3 领先。4 Mbps/90 时 B3 也领先 H4 0.3182 dB（CI 全负，接近边界）。
4. **固定权重模拟辅助 D3 在 val 上被完全选掉（w=1.0），没有正向证据。** 纯模拟时空先验 D2 仅 18.24 dB（3 Mbps/90 L10 槽），D1 数字中值 26.01 dB；混合越依赖模拟越差。因此 R≡D1、H4≡H6、PRAF(R)≡PRAF(D1) 在数值上严格成立。H4/H3 的收益可归因于数字-only 去噪参考，**不能归因于模拟帧反向帮助数字恢复**。
5. **H1 门控不是万能保护。** 1 Mbps/90 的原始数字已 29.035 dB，3×3 中值反而使其降到 27.388 dB；val 在 3 Mbps 上拟合的 F3 gate 在该档也略伤 H0（完整 −0.104 dB，CI 全负）。1 Mbps 应保留原数字，不能套用主条件固定中值/gate；这是已报告的失败边界。
6. **实测完整视频仍明显低于理想参考。** 主条件 I0（GT 参考 + PRAF(GT)）完整视频 26.603 dB/0.8467；H4 距其 −1.731 dB [−2.090,−1.445]。H4 仍低于纯数字中值，说明当前 PRAF 在真实数字仅做中值后尚无端到端系统优势。

结果表来自 `full_video.csv`；CI 为 27 场景 cluster bootstrap 5,000 次、seed 20261213，完整视频对每次重采样重算两端 MSE 后求 pooled PSNR 差。

## 1. 协议实现与防泄漏边界

- K=`frame % L == 0`：只允许真实数字 BMP D、其实际解调 JSON、以及只由合法观测构造的数字变体 D1/R。A：只允许真实模拟 BMP、冻结 SFP 输出和合法 A 邻居。
- `robust_reference_data.StrictReferenceDataset` 在 `__getitem__` 第一层再次检查 `frame % L`。邻居时间命中 K 时从该变体的数字 key cache 取，目标为 K 的模拟槽永不加载。原视频、音频/数字另一模态、GT 都不进入候选推理。
- `data/.../prior/sfp_legal_A_test.npy` 只保留冻结 U1 teacher-only SFP 的合法 A 值（为 L∈{5,10,20} 的并集，`frame%20!=0`）；其余为 0 哨兵，具体 L 的禁止位置由 loader mask。没有用 K 时刻真实模拟或 SFP 特征来估 flow。
- keys 的 Farneback 目标只为 A 的 SFP prior；源为 D/D1/R 的 K 值。base neighbours 的源和目标只读合法 A prior，命中 K 的槽由 loader 替换为数字 key。`audit/slot_audit.csv.gz` 346,680 行覆盖三变体×六配置×所有 A 目标×8槽，记录 source、hash、flow target/scale、clamp、替换、尾部 duplicate、lookahead。
- 反向参考阶段 I：K 的 T 只用最近合法左右 A 的 SFP 输出（一维边界只右侧 hold；双侧中点各半 Farneback，用前后向一致性置信度融合），不读取 K 时刻模拟、数字 D 或 GT 来估流。阶段 II：R 作为参考源重新生成全部数字相关 key/邻居替换/warp，再冻结 PRAF；未把 PRAF 输出反馈回阶段 I。
- 源/权重/cache/output hash 记录在 `audit/asset_hashes.json`、各数组同名 `.json` 及 `audit/runtime_environment.json`。大缓存和权重本地保留，不进入 Git。

**防泄漏实测（T6）**：以正式 `StrictReferenceDataset` 加载样本，把 K 时刻 prior/邻居/key target 替换为会抛错的 poison，并把 GT 换成全零哨兵，冻结 PRAF 对三个 A 样本的输出与原输入**逐值相同（maxdiff=0）**，poison 读取记录为空。T5 对 18 个 key 文件逐一按 hash 验证，并实际调用 Farneback/warp 重算 72 个样本逐像素 exact；T14 验证单独构建的 R 参考前向在 6/6 配置与 D1 字节相同。

## 2. Val 校准（测试前冻结）

文件：[`configs/val_calibration.json`](configs/val_calibration.json)、[`configs/gate_D.json`](configs/gate_D.json)、[`configs/gate_D1.json`](configs/gate_D1.json)。仅用 val 场景 216–242、3 Mbps/90、L=10。

- **数字-only 中值核**：比较 3/5/7，val 纯数字完整视频 pooled PSNR 为 **26.465 / 24.305 / 23.077 dB**；选 **3×3**。该核全局固定，未按 test 调。
- **固定参考融合权重 w**（`R_K=round(w D1_K+(1−w)T_K)`）：网格 0/.25/.5/.75/1 的 val K槽 pooled PSNR 为 **18.357 / 20.330 / 22.649 / 25.095 / 26.481 dB**；选 **w=1.0**。因此 D3 退化为 D1。
- **F2 固定 alpha**（`Y=clip(S+alpha(P−S))`，A only，K=D）：val 完整视频为

| alpha | 0 | .25 | .5 | .75 | 1 |
|---:|---:|---:|---:|---:|---:|
| pooled PSNR | 21.221 | 21.977 | 22.445 | **22.516** | 22.169 |
| SSIM | 0.5894 | 0.6281 | 0.6320 | 0.6146 | 0.5857 |

选 **alpha=0.75** 固定用于 F2。

- **F3 gate**：小线性岭回归预测每帧连续 alpha，标签是 val 上由 SFP/PRAF 输出和 GT 得到的 MSE-oracle `alpha*=clip(<G−S,P−S>/||P−S||²,0,1)`，不是测试标签。特征仅接收端可见：真实 JSON 元数据（`frame_correlation`、sync/predicted rows、clock error、filled rows等）或合法参考/模拟 SFP 图像域残差、模型输出差等；比较 metadata-only、image-only、combined 三种，按 val 场景分 6 折选 ridge 正则后全 val 重拟合，**combined 被选中**。gate D 在 val 完整 22.5883 dB（metadata-only 22.5419、image-only22.5878）；gate D1 的 val 23.2381、均值 alpha≈0.989。
- **这是 val-only 轻量线性门控，不是用 train 训练的新网络。** 没有在 test 上调阈值、融合参数或选择模型；train 全量重建和 F4/像素级 gate 留作 P1/deferred。

## 3. S1 主结果：3 Mbps/90 dB，L=10，27 测试场景

### 3.1 完整视频 / 参考槽 / 非参考槽

| 臂 | 完整视频 pooled PSNR | 完整 SSIM | K 参考槽 pooled | A 非参考 pooled | A PSNR 均值 | A SSIM |
|---|---:|---:|---:|---:|---:|---:|
| B0 纯模拟 raw | 18.134 | 0.3104 | 18.164 | 18.130 | 18.270 | 0.3104 |
| B1 纯模拟 SFP（新 FP32） | 21.624 | 0.5779 | 21.617 | 21.624 | 21.883 | 0.5779 |
| B2 纯数字原始 D | 17.361 | 0.3695 | 17.367 | 17.360 | 17.362 | 0.3696 |
| **B3 纯数字 D1（3×3 中值）** | **26.002** | **0.8110** | **26.012** | **26.000** | **26.373** | **0.8110** |
| H0/F0 D+PRAF(D) | 21.936 | 0.5811 | 17.367 | 22.944 | 23.136 | 0.6047 |
| F1 D 槽+SFP fallback（A α=0） | 20.955 | 0.5570 | 17.367 | 21.624 | 21.883 | 0.5779 |
| F2 固定 α=.75 | 22.340 | 0.6077 | 17.367 | 23.520 | 23.731 | 0.6342 |
| **F3/H1 动态 gate(D)** | **22.405** | **0.6193** | 17.367 | **23.616** | **23.848** | **0.6471** |
| F-oracle alpha（GT 诊断，不可部署） | 22.424 | 0.6200 | 17.367 | 23.644 | 23.876 | 0.6479 |
| F-oracle PSNR（逐帧选 S/P，诊断） | 21.979 | 0.5913 | 17.367 | 23.004 | 23.204 | 0.6160 |
| H2 R+PRAF(D) | 23.170 | 0.6253 | 26.012 | 22.944 | 23.136 | 0.6047 |
| H3 D+PRAF(R) | 23.152 | 0.7171 | 17.367 | 24.762 | 25.171 | 0.7557 |
| **H4 R+PRAF(R)** | **24.872** | **0.7613** | **26.012** | **24.762** | **25.171** | **0.7557** |
| H5 R+gate(PRAF(R)) | 24.871 | 0.7610 | 26.012 | 24.761 | 25.171 | 0.7554 |
| H6 D1+PRAF(D1) | 24.872 | 0.7613 | 26.012 | 24.762 | 25.171 | 0.7557 |
| I0 GT+PRAF(GT)（oracle） | 26.603 | 0.8467 | ∞/null | 26.145 | 26.808 | 0.8297 |

`H4≡H6` 因 val 选 w=1。`I0` 的 K 槽为无损 GT：MSE=0、SSIM=1、PSNR=null/∞，不赋有限值；其 pooled PSNR 只由完整视频 MSE（含 A 的有限误差）得到。表中 pooled 与逐帧 PSNR 均值严格分列。

### 3.2 关键配对差（完整视频 pooled PSNR，27 场景 cluster bootstrap）

| 对比 | 差值 dB | 95% CI | 场景 pooled 胜率 | 帧 MSE 胜率 | SSIM 差 [CI] |
|---|---:|---|---:|---:|---|
| H1−H0 / F3−F0 | **+0.4685** | [+0.4032,+0.5446] | 27/27 | 89.44% | +0.03820 [+0.03065,+0.04576] |
| H2−H0（只改 K 输出） | **+1.2333** | [+1.1245,+1.3573] | 27/27 | 10.0% | +0.04420 [+0.04059,+0.04772] |
| H3−H0（只改参考输入） | **+1.2154** | [+1.0923,+1.3597] | 27/27 | 90.0% | +0.13596 [+0.12060,+0.15106] |
| H4−H0（联合） | **+2.9356** | [+2.6130,+3.3228] | 27/27 | 100% | +0.18016 [+0.16164,+0.19845] |
| H4−H3（再改 K 输出） | +1.7202 | [+1.5156,+1.9749] | 27/27 | 10.0% | +0.04420 [+0.04059,+0.04772] |
| H4−H2（再改参考输入） | +1.7023 | [+1.4820,+1.9779] | 27/27 | 90.0% | +0.13596 [+0.12060,+0.15106] |
| H5−H4 | **−0.00080** | [−0.00129,−0.00035] | 6/27 | 20.0% | −0.00030 [−0.00037,−0.00023] |
| H6−H0 / H4−H0 | +2.9356 | 同 H4−H0 | 27/27 | 100% | 同 H4−H0 |
| B3−H4 | **+1.1296** | [+0.8629,+1.4064] | 25/27 | 82.78% | +0.04972 [+0.03983,+0.05986] |
| B3−B2 | +8.6403 | [+8.0546,+9.2724] | 27/27 | 97.22% | +0.4415 [+0.4054,+0.4768] |
| H0−B1 | +0.3128 | [+0.0411,+0.5494] | 16/27 | 81.67% | +0.00320 [−0.02348,+0.03184] |
| H4−B1 | +3.2484 | [+3.0570,+3.4568] | 27/27 | 100% | +0.18337 [+0.16956,+0.19803] |
| F2−F0 | +0.4033 | [+0.3557,+0.4540] | 27/27 | 88.67% | +0.02656 [+0.02269,+0.03043] |
| F3−F1 | +1.4493 | [+1.3365,+1.5677] | 27/27 | 90.0% | +0.06231 [+0.04604,+0.07996] |
| F3−F2 | **+0.0652** | [+0.0404,+0.0934] | 25/27 | 63.0% | +0.01164 [+0.00781,+0.01556] |
| F-oracle alpha−F0 | +0.4877 | [+0.4207,+0.5641] | 27/27 | 89.81% | +0.03890 [+0.03149,+0.04645] |
| I0−H4 | +1.7307 | [+1.4452,+2.0901] | 27/27 | 98.93% | +0.08545 [+0.07461,+0.09750] |

**非参考目标（只评 PRAF 输出，2,430帧）**：H1−H0 pooled **+0.6717 [+0.5645,+0.8017] dB**，SSIM +0.04245 [+0.03406,+0.05084]，逐帧 MSE 胜率 **99.38%**；H3−H0 pooled **+1.8181 [+1.5833,+2.1122] dB**，SSIM +0.15107 [+0.13400,+0.16784]，逐帧胜率100%。H2−H0 非参考严格为0（只改 K），H4−H0 非参考同 H3−H0。B3−H4 非参考 **+1.2384 [+0.9490,+1.5374] dB**，B3−H5 +1.2393。H5−H4 非参考 −0.00086，说明 gate 对已很可靠的中值参考只有极小伤害、没有收益。完整配对见 `paired_ci.csv`（768 行 = 6配置×4集合×32对比；某些纯无损槽的无穷 PSNR 字段留空，绝不伪造100 dB）。

### 3.3 负增益、门控行为与 oracle

`gate_diagnostics.csv`（主条件 A 非参考，GT 只用于事后评价）：

| 臂 | alpha 均值/std | alpha<.5 比例 | 对 SFP 负增益帧 | 对 SFP PSNR 增幅均值 | 第5百分位 | 最差 |
|---|---:|---:|---:|---:|---:|---:|
| H0 原始 PRAF(D) | 1 / 0 | 0 | **9.26%** | +1.254 | **−0.514** | **−2.590** |
| H1/F3 gate(D) | 0.659 / 0.118 | 10.25% | **0%** | **+1.966** | **+1.126** | **+0.213** |
| H4 中值参考 PRAF(R) | 1 / 0 | 0 | 0% | +3.289 | +1.807 | +0.259 |
| H5 gate(PRAF(R)) | 0.991 / 0.00997 | 0 | 0% | +3.288 | +1.807 | +0.271 |
| F-oracle alpha（诊断） | 0.668 / 0.1146 | 9.26% | 0% | +1.993 | +1.156 | +0.214 |

- F3 把门控打开不足（<.5）的占10.25%；这些帧事后看仍可能受益，因此不是“拒绝=有害”的精确分类器。它把尾部从负值抬到全正，且比固定 alpha 好。oracle alpha 只再高0.019 dB（完整），说明剩余可改善空间已很小；oracle 不计入部署结果。
- F3 的特征消融仅在 val 选型：metadata-only 22.5419，image-only22.5878，combined **22.5883**（完整 pooled dB）。它是有监督 val 拟合，不是无监督质量估计器；其余配置的迁移表现必须看 S2，不能只报主条件。
- 图形：`figures/F-RR1` 主对照、`F-RR2` K/A/完整分解、`F-RR3` 负增益CDF与尾部、`F-RR5` 接收诊断/alpha分布。接收诊断分层受场景难度混杂，仅描述，不作因果或阈值结论。

## 4. S2 压力与泛化（全部已跑，冻结相同权重/val 参数）

### 4.1 完整视频 pooled PSNR（SSIM 见 `full_video.csv`）

| 配置（模拟固定300kSPS/90） | B1 SFP | B2 D | **B3 D1中值** | H0 | H1 gate(D) | H4 | H5 | H6 | I0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3M/90 L5 | 21.624 | 17.361 | **26.002** | 20.955 | 21.506 | 25.439 | 25.438 | 25.439 | 28.315 |
| 3M/90 L10 | 21.624 | 17.361 | **26.002** | 21.936 | 22.405 | 24.872 | 24.871 | 24.872 | 26.603 |
| 3M/90 L20 | 21.624 | 17.361 | **26.002** | 22.412 | 22.758 | 24.242 | 24.242 | 24.242 | 25.225 |
| 1M/90 L10 | 21.624 | **29.035** | 27.388 | 26.032 | 25.928 | 25.286 | 25.271 | 25.286 | 26.603 |
| 2M/90 L10 | 21.624 | 19.884 | **26.744** | 23.324 | 23.599 | 25.101 | 25.100 | 25.101 | 26.603 |
| 4M/90 L10 | 21.624 | 15.510 | **24.823** | 20.854 | 21.419 | 24.505 | 24.506 | 24.505 | 26.603 |

### 4.2 关键压力结论

- **3 Mbps 跨 L**：B3 是不随 L 变的纯数字中值，完整 **26.002**，在三个 L 都是最高部署臂。H4 随 L 加密改善（L20→L10 +0.630、L10→L5 +0.567 dB），但分别仍低于 B3 **1.760 / 1.130 / 0.562 dB**。H4−H0：L5 +4.484 [+4.058,+4.980]、L10 +2.936、L20 +1.830 [+1.601,+2.116]。H1−H0 gate 改善：L5 +0.551 [+0.487,+0.621]、L10 +0.468、L20 +0.346 [+0.287,+0.415]，均27/27场景 pooled 胜；不能把某个L的结果与另一L的完整帧混合比较。
- **公共目标 C（frame%5!=0，每配置2,160帧）**：3M的 B1/B3/H0/H1/H4/I0 pooled PSNR L5 为21.62/**26.00**/22.637/23.713/25.308/27.346，L10 21.62/**26.00**/22.888/23.605/24.795/26.229，L20 21.62/**26.00**/22.913/23.361/24.199/25.072。H4−H0公共目标 C：L5 +2.671 [+2.348,+3.059]、L10 +1.907 [+1.663,+2.210]、L20 +1.286 [+1.098,+1.517]；B3−H4公共目标 L5/L10/L20 +0.692/+1.206/+1.802 dB，B3在共同目标仍领先。C表仅用于跨L同身份配对，不替代完整视频。
- **2 Mbps 同衰减压力**：B3 26.744 > H4 25.101 > H0 23.324 > B1 21.624；H4−H0 +1.777 [+1.520,+2.095]，H1−H0 +0.275 [+0.234,+0.324]。B3−H4 **+1.643 [+1.328,+1.965]**。
- **4 Mbps/90 强退化压力**：H0 20.854 低于 B1 21.624（−0.770），H1 gate 拉回21.419（H1−H0 +0.565 [+0.486,+0.651]，27/27）但仍略低于B1；H4 24.505 显著高于H0/B1，但仍低于 B3 24.823 **−0.318 [−0.568,−0.061]**，而且 H5 对 H4 仅 +0.0012，不稳健。4 Mbps/90 是强压力点，不保证全面胜 B3。
- **1 Mbps/90 好参考保护失败（必须一起报告）**：B2 原始数字 **29.035** 是本配置最佳；D1全局中值降到27.388（−1.647），H4/H6 25.286，H5 25.271。主条件拟合的 H1 gate 从 H0 26.032 降到25.928（**−0.104 [−0.173,−0.054]**，仅5/27 scene pooled 胜），说明其未保护高质量参考。仍高于 B1 SFP 的21.624，但不能声称优于原数字或原始H0。按“事先val校准”未在test上改门限/关掉中值；1Mbps应作为未来rate-aware回退的动机。
- `common_targets.csv`、`per_condition.csv`、`per_scene.csv`、`restoration_ablation.csv` 和 `gate_diagnostics.csv` 提供逐集合/逐场景证据。

## 5. D0–D3 参考槽恢复与负结果

K 槽对 GT 的 pooled PSNR（3M/90）：D0 原始D **17.367**；D1 数字中值 **26.012**；D2 纯模拟时空先验 **18.238**；D3 固定混合 R **26.012**（val选w=1，等同D1）。不同L的D0/D1几乎不变（D1 L5/L10/L20=26.005/26.012/25.998），T只用相邻A所以 L20单侧/置信度不同但均约18.1。2 Mbps D1 26.760 vs D0 19.886；4 Mbps D1 24.887 vs D0 15.517；1 Mbps D1 27.410 vs D0 **29.037**（中值伤害）。“数字-only轻量去噪有效”是强正结果；“模拟辅助参考恢复”在主条件未获固定权重支持。没有训练学习式参考恢复器，因为无训练数字分支已明显且模拟固定融合在val完全退化为数字分支；是否用更细的局部/学习方法需先验证，不写成实验结论。

## 6. 防泄漏与回归验收

- `audit/tests_output.txt`（与本地 tests.log 同内容；`.log` 被仓库忽略，因此归档非忽略 `.txt`）**14/14 PASS**：冻结权重/val配置；availability mask计数；prior只合法A；D1/D2/R/D3公式与边界；72样本实际Farneback/warp重算+key hash唯一性；poison/GT哨兵下实际StrictDataset+冻结PRAF输出不变；alpha0/1逐像素精确、空batch/非法alpha拒绝；合成平移对齐方向；真实JSON字段/门控特征组/alpha范围；291,600行完整身份与F/H臂严格组成恒等；三集合MSE/SSIM加权和pooled公式；768行bootstrap重算max CI误差约7e-15 dB；346,680行槽级审计；R/D1前向字节一致。
- **T8 修复**：`real_digital_tests.py` 由“hash不在dict的tuple键中”改为与哈希值比较；上一轮12项测试复跑12/12 PASS。新T5同时要求各变体六配置key hash不重复、D≠D1/R、D1=R仅在val选w=1时有意相等，避免原T8空断言。
- **T10 生产路径**：新 `StrictReferenceDataset(verify_hashes=True)` 打开缓存要求summary+实际SHA一致、形状/dtype/kind校验；缺失/错误shape/hash由生产loader/构建器检验（T4/T5/T10/T14及slot audit）；旧测试保留，不把mock拒绝当生产验收。
- **S0 smoke**：`smoke/summary.json` 是三变体独立 `*_smoke` 输出：前两测试场景×100帧与正式预测 **exact**；新H0完整视频21.936323 vs 上轮21.942885（差0.00656 dB），非参考逐帧均值23.136449 vs 上轮23.146653（差0.01020 dB），均<0.02；来自严格重建缓存及浮点舍入差，无事后修正SFP。B1新FP32完整21.6236与上轮修正值吻合。
- 主SFP：新 `sfp_eval_fp32` 全帧2700、raw evaluated against clean GT、no autocast、保存FP32；B1无fix脚本。模型推理PRAF保持与上轮一致的冻结CUDA autocast FP16→输出float32，以复现U1；SFP输入到PRAF的uint8 prior为冻结teacher-only。评分SSIM统一项目11px Gaussian σ1.5、[0,1]MSE；与上游7×7仅源审计，不混比。

## 7. 运行开销、Look-ahead与边界

- 全部是**离线、非因果/双向**结果：参考 PRAF 在A用邻居±1..3和下一K，最大 look-ahead L−1个数字参考帧间隔（L5/10/20=4/9/19），未来模拟邻居最多3帧；T_R阶段内部K还需右侧一个A SFP。因此不是实时零延迟。
- `runtime.csv`：RTX 5070 Ti Laptop 12GB，SFP FP32新评测约65.1s/2700帧=**24.1 ms/帧**；冻结PRAF约85.7–93.5s/配置=**35–38 ms/帧**（离线，不含Farneback建缓存/评分）。Farneback/中值/键warp建缓存为CPU一次性：主L10 T约2.7s/27场景，六配置键约4.5–5.4s/27场景，基础邻居测试集约14s；全部记录在各summary及runtime.csv。时延估计按未压缩帧长/码率（模拟帧0.256s；1/2/3/4Mbps帧0.6144/.3072/.2048/.1536s），不是实测端到端传输时延；没有等空口时长/能耗/总资源结论。
- 模型/权重/采集有限：冻结U1、single seed、仅27 test scenes；新T/R与R是CPU数字处理；无新采集、无85dB模拟、无学习式VFI、无因果对照、无F4像素gate、无train监督门控；F3线性模型仅在val拟合，可能对其它域失配（1Mbps已验证）。
- 方法定位：**有效的是输出层可靠性融合（小正收益）与数字-only中值清理数字参考/纯数字（大正收益、强基线）**；模拟反向辅助参考的固定方案和固定中值在全域不成立。当前不应宣称所提混合超过纯数字B3或达理想参考；1Mbps优先原数字。所有失败例/负收益/边界保留在逐帧与图中，没有设置必须提高若干dB才验收的硬性成功条件。

## 8. 文件索引

- 表与指标：`per_frame.csv.gz`（6配置×18臂×2700=291,600行；stage/arm/alpha/无限标志）、`per_scene.csv`、`per_condition.csv`、`full_video.csv`、`reference_only.csv`、`nonreference_only.csv`、`common_targets.csv`、`paired_ci.csv`、`gate_diagnostics.csv`、`restoration_ablation.csv`、`receiver_diagnostics.csv`、`runtime.csv`。
- 配置/收据：`configs/val_calibration.json`（中值核、混合权重、F2 alpha及候选）、`configs/gate_D.json`、`configs/gate_D1.json`（特征组消融/正则/系数）、`configs/commands.md`（执行命令）、`smoke/summary.json`、`smoke/smoke_output.txt`。
- 审计：`audit/tests_output.txt`、`audit/tests_summary.json`、`audit/tests_console.txt`、`audit/availability_mask.csv.gz`、`audit/slot_audit.csv.gz`、`audit/asset_hashes.json`、`audit/runtime_environment.json`；原始接收字段在各配置 `data/robust_reference_20261219/receiver_metadata/` 与 `receiver_diagnostics.csv`。
- 图：`figure_index.csv`、`figures/captions.md`、F-RR1 主六臂、F-RR2 K/A/完整分解、F-RR3 负增益CDF/尾部、F-RR4 码率/密度泛化、F-RR5 接收诊断/gate alpha、F-RR6 推理成本、F-RR7.1–7.6 定性（中位增益、最差增益、同步异常、高质量参考、边界单侧、低时间置信度/遮挡代理，含64×64 ROI与manifest）；PNG+PDF。GT/隐藏数字在定性图只用于展示/评分，不进入在线候选；高质量参考/ROI点选择明确是事后展示规则，不是调参。
- 代码：`robust_reference_spec.py`（协议常量和路径）、`robust_reference_build.py`（隔离缓存/法向warp/中值）、`robust_reference_data.py`（严格loader/真实JSON字段）、`robust_reference_infer.py`（冻结前向）、`robust_reference_metrics.py`（统一度量/融合）、`robust_reference_features.py`、`robust_reference_gate.py`、`robust_reference_finalize.py`、`robust_reference_reports.py`、`robust_reference_audit.py`、`robust_reference_tests.py`、`robust_reference_figures.py`、`robust_reference_qualitative.py`、`robust_reference_smoke.py`、`robust_reference_calibrate.py`。
- 大文件仅在本地 `data/robust_reference_20261219/`：严格prior、D/D1/T/R、keys/neighbors、SFP FP32、PRAF float32预测及gate特征；不进Git。上一轮结果保留，仅修正并复跑其T8测试证据。
