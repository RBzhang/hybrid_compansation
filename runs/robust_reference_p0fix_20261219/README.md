# 2026-12-19 鲁棒参考 P0 修复与公平数字基线（feat/analog-v3）

任务书：[`docs/ROBUST_REFERENCE_P0_FIX_TASKS_20261219.md`](../../docs/ROBUST_REFERENCE_P0_FIX_TASKS_20261219.md)。
执行起点：`d645c0e`（拉取修复任务）。代码/结果/报告与本报告同一提交；旧实验归档 `runs/robust_reference_20261219/` 保留不改。新缓存只在 `data/robust_reference_p0fix_20261219/`，新结果只在 `runs/robust_reference_p0fix_20261219/`。
主条件仍为模拟 300 kSPS/90 dB + 实测数字 3 Mbps/90 dB、L=10、测试 243–269（27×100=2,700 帧）；固定 train000–215 / val216–242 / test243–269，U1 SFP raw24k / PRAF EMA52k SHA 未变。

## 0. 完成状态与结论摘要

| 项 | 状态 | 依据 |
|---|---|---|
| P0-A1 修正中点方向/坐标域，T-average / T-corrected / legacy | **pass** | `robust_reference_build.py::target_to_source_displacement/interpolate_midpoint`；T5 合成完美流 + 真实 Farneback；F-FIX1；`restoration_ablation.csv` |
| P0-A2 val 重标定，固定后复评，D/H/F 主条件与六配置 | **pass** | 新 `configs/val_calibration.json`、`gate_D.json`、`gate_D1.json`、新的 T 特征；w 仍=1，R≡D1 |
| P0-B 统计 N / 绝对值 / ∞胜率 / 门控分母修正 | **pass** | `audit/stats_correction.json`、新 `paired_ci.csv`、`gate_diagnostics.csv`；T10–T13 |
| P0-C B2保留、B3正式强基线、B4公平自适应、H7同处理混合 | **pass** | 新 20 臂×6配置×2700=324,000 行；`digital_select_*.csv`、`full_video.csv` |
| P0-D 数字-only D-id/D-med/D-select，val OOF/冻结策略 | **pass** | val 四码率/JSON 特征；1 Mbps val-OOF β岭门控；2–4 Mbps 固定 median3；test仅评价 |
| 新协议/防泄漏/回归自动测试 | **pass（17/17）** | `audit/tests_output.txt`、`audit/tests_summary.json`；真实 loader+PRAF 哨兵不变；新 slot audit 462,240 行 |
| S0 独立 smoke | **pass** | `smoke/summary.json`：D/D1/R smoke 与正式前两场景 exact；H0 回归见下 |
| D-select 进一步 H8/H9/像素门控/训练式参考恢复 | **deferred** | 本轮先完成 B4/H7 公平数字对照；不默认新网络 |
| 时序差分误差 | **deferred** | 本轮归档为逐帧指标/预测数组，未新增完整输出视频的时序差分表，不声称更稳定 |
| 85 dB 模拟 / 统一时频资源 / 大规模训练 | **deferred** | 不在本轮 P0 范围；不报告假混合或等资源优势 |

**本轮改变了什么：**

1. **真正的中点修复有效但不足以让固定模拟反辅胜出。** val K槽：旧错误方向 legacy **18.358 dB**，无对齐 average **19.597**，修正后 target→source 中点 **20.391**（+0.794 vs average，+2.033 vs legacy）；数字中值 D1 **26.481**。混合权重网格 val 仍选 **w=1.0**，所以 D3=R≡D1，H4≡H6，不能归因于模拟反向帮助。Test K槽 corrected **20.396** > average19.480 > legacy18.239，数字中值26.012。
2. **统计修复主要改报告标签/绝对值，不改主配对差。** 旧576行子集 `n_frames` 全误写2700；1,140个绝对PSNR单元偏差>1e-6；主L10参考槽绝对PSNR高10 dB、非参考高0.4576 dB、公共目标高0.9691 dB。两端共同偏移抵消，所以 pooled差/场景CI保持。新报告按mask真实N/绝对MSE重算；∞支持正确胜率。
3. **数字自适应去噪给出新的强正结果，首先保护1 Mbps。** val：1 Mbps raw29.089 / median27.874，raw逐帧更好1431、median更好1269；只有median伤害的原始现象并非全局中值不可救。val场景分组OOF的软β门控 **29.766 dB**（raw+0.677），选 λ=3；冻结后test **B4=30.014 dB/SSIM0.9023**，高于raw **29.035**（**+0.9791 [+0.3190,+1.6505]**）和median **27.388**（**+2.6268 [+2.3954,+2.8196]**）。2/3/4 Mbps的B4精确等于median3：26.744/26.002/24.823 dB，不丢已有收益。
4. **公平强基线仍领先现有混合，H7没有逆转。** 主条件3M/L10 B3/B4=**26.002** > H7 **24.872** > H1 **22.403** > H0 **21.936**；H7来自B4的参考输入在2–4 Mbps及3M各L与H4/H6完全相同（β=1），1M才不同。1M：B4 **30.014** 最强；H7 **25.975**，比H6/H4 +0.688，但仍比H0 −0.057且远低于B4 **−4.040**。本轮的混合并未超过公平数字强基线。
5. **修正T后重拟合门控结论方向保持，但迁移更差需如实报告。** H1−H0主完整 **+0.46649 [+0.40128,+0.54224]**、非参考 **+0.66873 [+0.56189,+0.79885]**，SSIM +0.03802；新完整22.402816比旧22.404822低约0.0020 dB。新门控把A非参考PRAF对SFP负增益 **9.26%→0%**，原始225个P-有害帧全部改善，软降权部分P-有益帧5.17%（α<.5仅是降低信任，**完全回退率0%**）。但1M H1−H0 **−0.2517 [−0.3710,−0.1615]**，比旧门控的−0.104更差；不能宣称门控全域保护。

## 1. P0-A 中点修复与重标定

### 1.1 生产实现

`target_to_source_displacement(F,tau)` 在 forward flow 的**源坐标域**解 `w=-tau*F(x+w)`，12次迭代。Farneback(left,right) `F_LR`把左源点映射到右参考点；`warp_image` 在目标坐标 `x` 读取 `im(x+w)`，因此中点左源应读 `x-.5d`、右源 `x+.5d`，与旧 `+0.5F` 反号。右侧同理用反向流 `F_RL` 和 `1-tau`。双侧权重由源坐标FB一致性误差 `||F+反向F(x+F)||` transport到中点样本，并用坐标有效mask；总置信度≤1e-6完全无有效样本时回退到**无对齐双侧平均**，单侧仍hold，不访问k时刻模拟/SFP/GT。对于非刚性/遮挡/大位移这是近似，FB不保证真实遮挡真值，失败用单侧/平均/保守数字回退；本轮固定 R 最终整个选择D1，故生产R不会把近似T注入最终参考。

- `T-corrected`：新生产公式。
- `T-average`：同一合法A左右SFP输出无对齐算术平均，内部同身份消融。
- `T-legacy wrong direction`：旧 `+0.5*flow`，保留仅诊断，**不参与候选择优**。
- k=0无左A，只用右侧A1 hold；k=110等内部半时τ=.5由实际等距邻帧决定；不跨场景；只读取合法A。`T_L{gop}_diagnostics.csv`带tau、valid fractions、fallback、权重、FB error。

### 1.2 val候选与选择（测试前冻结）

`configs/val_calibration.json`，val 216–242，3 Mbps/90、L=10、K槽270帧：

| val K槽 | D0 raw | D1 median3 | T-average | T-corrected | T-legacy诊断 | D3(w=1)=D1 |
|---|---:|---:|---:|---:|---:|---:|
| pooled PSNR | 17.393 | 26.481 | 19.597 | **20.391** | 18.358 | **26.481** |
| SSIM | .3359 | .8419 | .5077 | .5697 | .4552 | .8419 |

w网格 {0,.25,.5,.75,1}：20.391/22.122/23.996/25.704/**26.481** dB→仍选 **w=1.0**。D1核 val 3/5/7候选26.465/24.305/23.077仍选3×3。F2固定标量α网格仍选 **0.75**（完整 val 22.516）；新D/S/P与上一轮相同，故F2数值未变，但已在新namespace独立重算收据。新T、R、features、gate在`p0fix`独立生成；旧T/R/旧gate未复用；只有重建后prior/neighbor/D/D1/R key SHA与旧完全相同才复用冻结前向，并在预测JSON写`reused_hash_equivalent`证明。

Test真实K槽（仅展示同一已冻结方法）：D0 17.367、D1 26.012、T-average19.480、T-corrected **20.396**、T-legacy诊断18.239、D3w1=26.012 dB。`restoration_ablation.csv`逐配置留存。

## 2. 修复统计口径（P0-B）

### 2.1 已确认并修复的错误

`audit/stats_correction.json`从旧逐帧dump独立重算旧 `paired_ci.csv`：

- **576/576** 旧行 `n_frames=len(bool_mask)=2700`，reference/nonreference/common均错；被审的1,140个非有限绝对PSNR单元偏差>1e-6。按真实N=270/2430/2160重算，主L10 H1完整值不变；参考槽旧27.367→17.367（−10 dB），非参考旧24.073→23.616（−0.4576），公共目标旧24.574→23.605（−0.9691）。两端都加同一错误常数导致 pooled差值0.468499不变、场景bootstrap CI不变。新`paired_ci.csv`936行（6配置×4集合×39对比）所有N、绝对PSNR、差值和CI均用真实mask独立核对，不人工减常数。
- **∞胜率**：旧 `win_a=(pa>pb)&(finite_a|~finite_b)` 排除了 a=∞,b有限胜出；新用IEEE `>`/`==`/`<`，显式报告 `frame_psnr_win_rate_all`、`frame_psnr_tie_rate`、`frame_psnr_win_rate`（非平局分母）、`frame_psnr_loss_rate_all`、`frame_mse_win_rate`、`frame_mse_tie_rate`。I0-GT参考槽PSNR=∞/MSE0/SSIM1，win_all=1、tie=loss=0；完整I0-H0 finite共同样本只2430(A)，非参考不混∞；∞−∞不求均值。完整I0-H0 pooled差4.6663可算因MSE均有限混合（K MSE0），不把∞当100dB。
- **门控诊断**：`gate_diagnostics.csv` 36行，N真实（2160/2430/2565按L）。原候选P=未融合PRAF；对H1 P=H0；对H5 P=H4；S=B1 SFP。GT仅事后统计：主H0 P-beneficial2205、有害225、tie0；H1软降权(`α<.5`)的P-beneficial率**5.17%**，完全回退(`α≈0`)率**0%**；对225个P-有害帧 final改善100%；报告措辞为“软降权/降低信任”，不再叫硬拒绝。F-oracle alpha是**每帧一个标量**的MSE线性插值oracle，不是逐像素oracle；F-oracle PSNR是逐帧选整幅S/P，两者分开诊断。
- `mean_psnr_finite_diff`只对共同有限身份按场景计算；无共同有限帧留空，不写有限伪值。PSNR逐帧均值、pooled=-10log10(mean MSE)、参考/非参考/完整/公共集合严格分列；11px Gaussian SSIM、[0,1]MSE不变；bootstrap 5,000次seed20261213，完整pooled差每次重采样两端重算MSE。时序差分误差本轮**deferred**。

### 2.2 修复后主表（3M/90、L=10；pooled PSNR/SSIM）

| 臂 | 完整2700 | K参考槽（270） | A非参考（2430） | 说明 |
|---|---:|---:|---:|---|
| B0 analog raw | 18.134 / .3104 | 18.164 | 18.130 | 保留 |
| B1 analog SFP FP32 | 21.624 / .5779 | 21.617 | 21.624 | 新FP32，干净GT直接评，无fix脚本 |
| B2 pure digital raw | 17.361 / .3695 | 17.367 | 17.360 | 保留 |
| **B3 pure digital median3** | **26.002 / .8110** | 26.012 | 26.000 | 正式强基线 |
| **B4 D-select digital** | **26.002 / .8110** | 26.012 | 26.000 | 主条件β=1与B3相同；1M才不同 |
| H0 / F0 D+PRAF(D) | 21.936 / .5811 | 17.367 | 22.944 | 未改预测回归 |
| F1 D槽+SFP fallback | 20.955 / .5570 | 17.367 | 21.624 | α=0 |
| F2 固定α=.75 | 22.340 / .6077 | 17.367 | 23.520 | 原固定权重保持 |
| **F3 / H1 动态β门控(D)** | **22.403 / .6191** | 17.367 | **23.613** | 新T特征val重拟合 |
| F-oracle逐帧标量α（诊断） | 22.424 / .6200 | 17.367 | 23.644 | 不可部署上界 |
| F-oracle逐帧选S/P（诊断） | 21.979 / .5913 | 17.367 | 23.004 | 不可部署 |
| H2 R+PRAF(D) | 23.170 / .6253 | 26.012 | 22.944 | 只改K输出 |
| H3 D+PRAF(R) | 23.152 / .7171 | 17.367 | 24.762 | 只改参考输入 |
| **H4 R+PRAF(R)** | **24.872 / .7613** | 26.012 | 24.762 | R≡D1 |
| H5 R+gate(PRAF(R)) | 24.871 / .7610 | 26.012 | 24.761 | gate D1几乎全1，微伤 |
| H6 D1+PRAF(D1) | 24.872 / .7613 | 26.012 | 24.762 | H4/H6全预算逐帧相同 |
| **H7 B4+PRAF(B4)** | **24.872 / .7613** | 26.012 | 24.762 | 主条件B4=median→H7=H4/H6 |
| I0 GT+PRAF(GT) | 26.603 / .8467 | ∞/null | 26.145 | oracle |

主条件配对（完整pooled，27场景bootstrap）：H1−H0 **+0.46649 [+0.40128,+0.54224]**，全样本帧MSE胜率89.44%、平局10%（K位置两臂输出同为D）、无负增益；SSIM **+0.03802 [+0.03040,+0.04559]**。非参考H1−H0 **+0.66873 [+0.56189,+0.79885]**、SSIM +0.04225。F3−F2完整+0.06316 [+0.03727,+0.09187]、非参考+0.09241 [+.05339,+.13867]；F3−F0与H1−H0相同。F-oracle alpha−F0完整+0.48766 [+.42067,+.56412]，F3距该逐帧标量oracle点值仅22.423979−22.402816=**0.02116 dB**，剩余空间很小。H4−H0 +2.93560 [+2.61299,+3.32278]；H4−H6精确0（win/tie/loss=0/1/0）；B3−H4 +1.12959 [+.86289,+1.40640]，SSIM+.04972；H5−H4 −.00089 [−.00137,−.00042]，H5相对H4轻微伤害。H4/H6/H7主条件逐帧一致，说明w=1的固定模拟辅助无贡献；H4仍低于B3/B4约1.13dB，距I0 −1.731dB。

主条件门控：H0 PRAF(D) 负增益225/2430=9.26%，PSNR对SFP平均+1.254、q05−.514、min−2.590；H1 α均值.659/std.1192，α<.5占10.58%，最终负增益0%，平均+1.963、q05+1.126、min+.213；F-oracle标量α平均.668。H4(P=H4)最终负增益0%、平均+3.289、q05+1.807、min+.259；H5 α均值.9918，近恒等，收益+3.288略低。新H1比旧门控主值−0.002dB；1M更差，见下。

## 3. P0-D：公平数字去噪与 B4/H7

### 3.1 val-only D-select

`configs/digital_select.json`、`digital_select_val.csv`、`audit/digital_selector_runtime.json`。所有特征来自合法当前数字帧D、其中值M和实际JSON：33维=11接收字段（bit_rate、frame_correlation、row_sync_false_n、predicted_rows_n、filled、clock、row_corr等）+22图像残差/脉冲/梯度/饱和统计。GT只构造val训练标签；test标签未用于拟合/选型。

val结果（2700帧/码率）：

| 数字配置90 dB | raw pooled/SSIM | median3 pooled/SSIM | 逐帧raw更好/median更好 | val策略 |
|---|---:|---:|---:|---|
| 1 Mbps | 29.089 / .8767 | 27.874 / .8859 | 1431 / 1269 | **逐帧软β岭回归**；OOF29.766/.8970，λ=3；config-level raw29.089被OOF超过 |
| 2 Mbps | 19.954 / .4699 | **27.227 / .8692** | 0 / 2700 | 固定median3 |
| 3 Mbps | 17.393 / .3363 | **26.465 / .8417** | 0 / 2700 | 固定median3 |
| 4 Mbps | 15.477 / .2524 | **25.233 / .7788** | 0 / 2700 | 固定median3 |

1M β*监督=逐帧MSE线性插值最优`clip(<G-M,D-M>/||D-M||²,0,1)`（M=median3）；用6个场景折OOF预测，正则网格λ选3后全val重拟合冻结。策略用可见bit_rate：已知配置1M走β模型，2/3/4M输出β=1中值；不使用真实衰减/GT/BER/LLR/未保存字段。Test β均值.566/标准差.120，β<.5占27%，没有全0/全1极端；ω可部署输出连续D_q=(1−β)D+βM经round到uint8，β=0/1情形精确D/M。Val β均值.503。**gt raw-or-median oracle**只是诊断：test1M硬oracle29.435甚至低于软B4 30.014（互补误差使软融合更好；硬oracle不是软方法上界），val硬oracle30.140。2–4M硬oracle=median。Val OOF/refit证据在JSON；未用test调λ/阈值。

### 3.2 test六配置：B4公平纯数字与H7同处理混合

完整视频pooled PSNR（SSIM见 `full_video.csv`、`digital_select_test.csv`）：

| 配置 | B2 raw | B3 median3 | **B4 D-select** | H0 | H1 | H4/H6 | H7 B4+PRAF(B4) | I0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3M L5 | 17.361 | 26.002 | **26.002** | 20.955 | 21.505 | 25.439 | 25.439 | 28.315 |
| 3M L10 | 17.361 | 26.002 | **26.002** | 21.936 | 22.403 | 24.872 | 24.872 | 26.603 |
| 3M L20 | 17.361 | 26.002 | **26.002** | 22.412 | 22.757 | 24.242 | 24.242 | 25.225 |
| 1M L10 | 29.035 | 27.388 | **30.014** | 26.032 | 25.780 | 25.286 | 25.975 | 26.603 |
| 2M L10 | 19.884 | 26.744 | **26.744** | 23.324 | 23.576 | 25.101 | 25.101 | 26.603 |
| 4M L10 | 15.510 | 24.823 | **24.823** | 20.854 | 21.409 | 24.505 | 24.505 | 26.603 |

1M B4 SSIM **.9023**，raw .8889、median .8553；相对B2/B3逐帧胜率72.96%/96.15%（对B2仍有27.03%帧退步，最差样例见 F-FIX3）。B4−B2 **+0.9791 [+.3190,+1.6505]**；B4−B3 **+2.6268 [+2.3954,+2.8196]**。2/3/4M B4与B3逐字节/预测完全相同（β=1），与B2差+6.860/+8.640/+9.313 dB。1M B4是全六配置最高部署PSNR；3M L5/L10/L20、2M、4M最优部署为B3/B4的26.002/26.002/26.002/26.744/24.823。4M/90是压力设计点。

H7在β=1的配置严格等于H4/H6：3M L5/L10/L20=25.439/24.872/24.242，2M=25.101，4M=24.505；H7−H6精确0。因此这些配置**没有模拟或自适应额外贡献**，H7仍低于B4/B3（3M L5/L10/L20 −.562/−1.130/−1.760；2M−1.643；4M−.318）。1M是β非平凡唯一配置：H7 **25.975**高于H6/H4 **+0.6881 [+.5762,+.8186]**，但低于H0 **−.0571 [−.2016,+.0661]**（CI含0，不能称显著伤害/增益），远低于B4 **−4.0399 [−4.5630,−3.4985]**；H7-H4即.688。即B4有助重建参考输入相对中值参考，但仍无法抵消B4纯数字的强基线，也未超过H0。H7-H4/H6胜率等见 `paired_ci.csv`；没有H8/H9。

压力迁移：新门控H1在3M三档仍27/27场景pooled正（+0.550/+0.466/+0.345 dB）、2M +0.253、4M +0.555，均显著；但1M **−0.2517 [−0.3710,−0.1615]**，仅**2/27**场景pooled胜（.0741），H1=25.780低于H0=26.032且远低于B4；H5相对H4在1M −.0369、2M−.0045、3M−.0009及L20近似0/4M近似0，同样无自适应增益。门控重拟合用的T特征已修，旧门控不混入新主表。新H1主条件旧22.4048→新22.4028，小幅变化，非大改；新门控的1M迁移伤害扩大，是不可忽略的限制。

## 4. 验收、防泄漏与回归

- **17/17新测试全通过**：`audit/tests_output.txt`。包括T1权重/val选择；T2 availability mask；T3新T trio、重建缓存SHA等价与合法复用；T4真实T公式/边界/val排序；T5合成完美整数平移（正负水平、垂直、2D、零）逐像素零误差、错误方向被拒、真实Farneback+生产函数C MSE≈.0065 vs avg124/legacy265；T6实际StrictDataset+冻结PRAF在K模拟/prior/GT哨兵下输出maxdiff0；T7 alpha0/1逐像素精确/非法值拒；T8修正T特征重算、新gate系数、旧依赖列不同；T9 324,000行20臂身份；T10真实mask N/绝对PSNR；T11 72对比独立bootstrap误差0；T12∞胜/平/负分母与共同有限N；T13未融合P/S门控计数；T14 val-OOF/β边界/混合逐像素/2–4M B4==M；T15 slot462,240行含B4；T16旧归档保留及未改臂回归；T17 B4/H7运行与gate lookahead。
- **S0 smoke**：D/D1/R独立`*_smoke`与正式前两场景逐值相同；H0完整21.936323 vs旧21.942885（−.00656），非参考均值23.136449 vs旧23.146653（−.01020），均<.02 dB说明严格重建的浮点/缓存差，无事后修；主B1新FP32 21.6236与历史一致。
- **源/缓存/权重/预测**：`audit/asset_hashes.json`；旧权重SHA校验；新prior/neighbor/D/D1/R key SHA与旧一致；B4 key与预测新生成；D-select test仅用receipt验证未读GT；新T特征与旧不同；运行代码起点d645c0e+本提交工作树。Logger `.log`被忽略，测试/冒烟归档非ignore `.txt`与JSON。
- `robust_reference_p0fix_audit.py`独立量化旧错误；旧归档未修改。未改预测的B0/B1/B2/B3/F2/H0/H4/H6/I0新值与旧一致<1e-7dB；H1/F3与H5因T特征/gate重拟合有变化；H2/H3/H4值理论上不变与旧相同。

## 5. 运行、资源与限制

- `runtime.csv`：GPU RTX5070 Ti Laptop12GB；新SFP FP32约65s/2700=24ms/帧（离线），PRAF约85–94s/config≈35–38ms/帧（复用已有D/D1/R前向，B4六配置新跑）；Farneback/key构建约5s/27场景；D-select 1M线性β预测仅约0.000116 s/帧（CPU，已提取特征后），2–4M固定中值推理0学习开销。数字中值/缓存构建另有成本，未做硬件全系统实时测量。
- **Lookahead**：PRAF双向仍用未来邻居±1..3与下一K，最大L−1帧；T-dependent gate读取next K的T，而T(nextK)还需nextK+1的合法A；故软门控整体最大**L帧**（L5/10/20=5/10/20），不是实时。T corrected内部K需右侧一A；边界k0单侧hold。非因果、离线组合、不证明实时交付/总空口资源或能耗。数字参考占1/L仅payload占比，非总资源节省。
- 1M/2M/3M/4M均为A=90现有测压点，固定300kSPS模拟，不是对应100/200/400/500kSPS严格匹配；不把4M诊断当系统极限。无85dB模拟、无新硬件、无新时频资源统一测量。
- D-select是小型val监督折叠线性门控（非无监督）；test有27.0%的1M帧相对raw PSNR退步，仅pooled均值/WinCI正；真实部署需更多训练数据与校准，不把β当BER。未训练新网络、未做像素/patch gate(F4/H8/H9)、大联合重训、学习式反辅VFI。T corrected只对常量平移精确，一般非刚性/遮挡仍是近似且低置信回退；但val将此候选选掉w1，结论不依赖该近似带来正收益。时序差分误差deferred。

## 6. 文件索引

- **报告/配置**：`README.md`、`configs/commands.md`、`configs/val_calibration.json`（T候选/R网格/alpha）、`configs/gate_D.json`、`gate_D1.json`（val分组CV/特征组OOF/系数）、`configs/digital_select.json`（val四码率/Oracle/OOF/λ/系数）、`digital_select_val.csv`、`digital_select_test.csv`（各条件raw/median/B4完整/参考/非参考PSNR/SSIM/MSE、beta分布、胜率、CI、Oracle）、`audit/digital_selector_runtime.json`。
- **表**：`per_frame.csv.gz`（324,000行=6配置×20臂×2700，alpha/inf标志）、`per_scene.csv`（9,720行）、`full_video.csv`、`reference_only.csv`、`nonreference_only.csv`、`common_targets.csv`、`per_condition.csv`、`paired_ci.csv`（936行）、`gate_diagnostics.csv`（36行）、`restoration_ablation.csv`（36行含T average/corrected/legacy）、`receiver_diagnostics.csv`、`runtime.csv`。
- **审计/收据**：`audit/tests_output.txt`、`tests_console.txt`、`tests_summary.json`、`availability_mask.csv.gz`、`slot_audit.csv.gz`（462,240行含B4）、`asset_hashes.json`、`runtime_environment.json`、`stats_correction.json`、`smoke/summary.json`、`smoke/smoke_output.txt`。旧归档路径 `runs/robust_reference_20261219/` 只读保留。
- **图**：`figure_index.csv`、`figures/captions.md`；F-RR1主表含B4/H7、F-RR2 K/A拆解含B4/H7、F-RR3负增益CDF/尾含H7、F-RR4码率/密度泛化含B4/H7、F-RR5接收诊断/β、F-RR6推理成本、F-RR7.1–7.6旧主题新namespace重生成、**F-FIX1** T-average/legacy/corrected中点与ROI、**F-FIX2/FIX2b** B4三法柱与beta分布、**F-FIX3** 1M最差失败帧与误差图。PNG+PDF。
- **数据/代码**：大数组本地`data/robust_reference_p0fix_20261219/`（digital val/test四码率、strict A prior、T trio、R/neighbors、D/D1/R/B4 keys、SFP FP32、PRAF float32含B4、D-select features/beta/Q、receiver JSON字段）；新增`robust_reference_digital.py`、`robust_reference_p0fix_digital_report.py`、`robust_reference_p0fix_audit.py`、`robust_reference_p0fix_tests.py`、`robust_reference_p0fix_figures.py`；更新`robust_reference_build.py`（中点生产函数/T trio/B4 variant）、`reports.py`（N/绝对值/∞胜率/门控分母）、`finalize.py`（20臂）、`audit.py`（B4/lookahead）；旧归档不改。
