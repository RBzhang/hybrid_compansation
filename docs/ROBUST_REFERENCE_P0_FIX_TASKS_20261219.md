# 2026-12-19 鲁棒数字参考实验 P0 修复与公平基线任务书（feat/analog-v3）

状态：**待执行**。执行起点 [deba608](https://github.com/RBzhang/hybrid_compansation/commit/deba6081566940971a862be926a058bc6129133d)，前置[鲁棒参考任务书](ROBUST_REFERENCE_FUSION_RESTORATION_TASKS_20261219.md)、[现有实验报告](../runs/robust_reference_20261219/README.md)。仅更新实验仓库 `feat/analog-v3`，不修改 main、hybrid_receive 或 Hybrid_video；不覆盖已归档实验，不要求新采集85 dB数据、不要求重新训练U1或新增大型神经网络。

## 1. 审计证据与目标

已归档6配置×18臂×2700=291,600帧级记录。独立复核8748场景级行、324个完整/参考/非参考汇总以及576组对应场景bootstrap的差值和置信区间，主要数值一致（但子集绝对PSNR与样本数存在下述错误）。主条件300 kSPS模拟/90 dB、3 Mbps真实数字/90 dB、L10：

| 臂 | 完整 pooled PSNR (dB) | SSIM |
|---|---:|---:|
| B1 模拟+SFP | 21.624 | .5779 |
| B2 原始纯数字 | 17.361 | .3695 |
| B3 纯数字+3×3中值 | 26.002 | .8110 |
| H0 原始混合PRAF | 21.936 | .5811 |
| H1 可靠性感知混合 | 22.405 | .6193 |
| H4/H6 中值参考+PRAF | 24.872 | .7613 |
| H5 中值参考+门控PRAF | 24.871 | .7610 |
| I0 理想GT参考+PRAF | 26.603 | .8467 |

H1−H0 完整 +0.4685 [0.4032,0.5446] dB，非参考 pooled +0.6717 dB；非参考负增益225/2430（9.26%）降至0。H4−H0 完整+2.9356 dB，但验证集固定融合选w=1，R等于数字中值，**不能归因于模拟反向协助**。B3−H4 +1.1296 [0.8629,1.4064] dB；1 Mbps B2=29.035、中值后27.388，固定中值反而伤害较高质量参考。已有结果是独立实际接收帧的离线组合，没有等时频资源结论。

本轮P0目标：修复真正中间时刻插值与统计口径；将数字中值/质量自适应处理作为公平强基线；重新判断模拟反向辅助是否有证据。正负结果均接受，不设必须超过某方法或提高若干dB的硬阈值。

## 2. P0-A：修复中间帧时空插值方向并重新评估方案三

### A1. 明确光流方向和正确的插值实现

`robust_reference_build.py::stage_temporal()` 中当前实现 `left_mid=warp_image(sl, .5*flr)`、`right_mid=warp_image(sr, .5*frl)`。Farneback(sl,sr) 给左到右前向位移（定义在左图坐标），warp_image(im,flow) 则在目标坐标 x 处读取 im(x+flow(x))（反向采样）。对常量平移 d，时刻中点的左源采样应在 x−d/2，右源在 x+d/2；原代码方向相反，导致物体向外移动。**不要全局反转 warp_image 或已有从目标A向参考K估流的 PRAF key warp**；后者方向与目标到源的反向采样是一致的。本P0只修复T的中点构造与其必要后续缓存。

- 常量平移最小修正：使用 `warp_image(sl,-.5*flr)`、`warp_image(sr,-.5*frl)`，但一般空间变形中前向流场定义在源坐标而非中间目标坐标，直接负号仅为近似；明确记录使用的实现。优先实现目标到两源的中间流（例如迭代求逆：从目标 x 求源 u 满足 x=u+tau*f_lr(u)，另一源对应逆时刻，tau由实际帧索引决定；或可验证的 forward splat / 现有VFI），避免错误符号/坐标域。
- 双侧合成必须使用合法相邻A时刻，通常k−1和k+1；估流不使用k时刻真实模拟/SFP/GT。处理超边界、遮挡、饱和、上下边界、flow非有限值和置信度低区域：valid mask与前后向一致性用于权重，必要时单侧或原数字保守回退。首参考k=0按可见单侧A1；场景不可拼接。
- 同时保留旧T（标记legacy方向错误，不作有效对照结论）、无对齐双侧平均（T-average）、修复后的T（T-corrected），可另列单侧hold。统一输入SFP、同一K身份，避免把流程变化当作新网络增益。
- 新增真实中间插值单测：人工构造有纹理/方块/脉冲且整幅有已知整数平移的三帧，给出真实中间帧和完美双向flow，分别测常量正/负水平与二维位移、零运动、边界及单侧。对常量整数平移在有效区域应逐像素正确（考虑插值容差），错误方向版本必须被测试拒绝；再用真实Farneback+生产中点函数验证相较无对齐/错误方向的合理改进。不能只复算同一个错误表达式或只测试普通 target→reference 的单步warp；原T4/T8改为包含上述生产函数。对非匀速/遮挡明确近似和失败边界。

### A2. 先重新进行val-only校准，再固定测试

- 固定train 000–215/val 216–242/test 243–269，主条件3 Mbps/90 dB、300 kSPS/90 dB、L10；继续冻结 U1 SFP raw24k/PRAF EMA52k（核对旧SHA）。新T、估流及特征独立命名空间；不可复用旧T、R、依赖T的门控特征、gate参数与数字相关warp。
- 在val对D0原数字、D1 3×3中值、T-average、T-corrected、旧T（诊断）、R=round(wD1+(1−w)T-corrected) 的 K槽指标进行比较。用上一轮w网格{0,.25,.5,.75,1}，另记录全网格曲线，按val pooled PSNR择优、SSIM并列。若仍选w=1，**承认固定模拟辅助无增益**，不得在test手调权重；可以额外在val尝试不依赖GT的轻量局部可靠性融合（数字异常/运动遮挡），若超出时间则deferred，不要求训练网络。
- 在test评估同一已冻结方法的D0/D1/T-average/T-corrected/D3与H0/H1/H2/H3/H4/H5/H6；以H4−H6判断模拟辅助相对数字去噪的真正增益，H2−H0只改K输出、H3−H0只改非参考参考输入，H4完整恢复，H5加入门控。若R≡D1，必须重证合法K像素、数字warp及PRAF预测一致；允许经哈希证明后复用完全相同的PRAF前向，不为无变化重复耗时。如果R改变，所有R派生key/邻居碰撞槽及相关估流必须从实际R重建。
- 门控F3的特征含 `d_t_residual_mae_*`/ `t_std_mean`，依赖原错误T；修复后在val重新生成特征并重新冻结F3（D、D1/R分别）。保持F2固定权重及F-oracle作为诊断。若改选特征组，按val场景分折out-of-fold性能选型再全val重拟合；不要把全val拟合内指标当样本外泛化。全量test仅评价，不调参；展示新旧H1对比。若仅诊断原冻结门控则标明legacy，不将其与新T混用。
- 先主L10，再3 Mbps L5/20与1/2/4 Mbps L10；保持所有配置的合法K/A mask。记录双向lookahead（若门控读取下一K的T，其计算还需下一K之后的A，须计入真实整体lookahead），不声称实时。

## 3. P0-B：修复统计、验收以及报告表述

文件：`robust_reference_reports.py`、`robust_reference_tests.py`、`robust_reference_figures.py` 及相关报告产生程序。保留旧归档，修复代码后生成新目录的表和图。

1. **子集样本数和绝对PSNR错误**：`write_paired()` 中 `idx=_idx_for(...)` 是长度2700的布尔掩码；`len(idx)` 恒为2700。使用 `n=int(np.count_nonzero(idx))`（或 `sum(ca)` / masked array.size）计算`n_frames`与 `est_a=-10log10(sum_a/n)`、`est_b`。现有576行（reference/nonreference/common_targets）n_frames错误，有限绝对PSNR被高估（主L10参考槽高10dB、非参考槽高约0.458dB，公共目标高约0.969dB），但同集合两端偏移相消，pooled差值及scene bootstrap CI不受该错误影响。不要人工减固定量，按正确掩码重算。旧T12也用len(idx)进行自证，必须修正测试以独立计算真实N与绝对PSNR。
2. **门控诊断计数**：`write_gate_diagnostics()` 的 `n_nonref=int(len(idx))` 同样应取mask.sum()；无门控的alpha数组应采用选中帧数或实际mse.shape（严格检查维度）。当前比率、分位数对实际选中MSE/alpha计算，因此不因标签N错误而自动失效；修复后重算。
3. 统一PSNR胜率定义。现 `win_a=(pa>pb)&(finite_a|~finite_b)` 错误排除a为∞且b有限的真实胜出；使用支持∞的合法比较、正确ties、共同有效索引，另报告“全样本严格胜率、平局比例、非平局胜率”的明确分母。I0纯GT参考位MSE=0/SSIM=1、PSNR=∞（CSV空/null + 标志），不可将无穷填有限值；不对∞−∞求普通均值。
4. gate中“reject_beneficial/harmful”应相对于未融合PRAF(P)与SFP(S)的误差（用GT仅在事后统计），而非融合后Y与S的比较；软权重<.5仅是降低信任，不等同完全拒绝。明确条件分母、原候选优劣、回退后收益与误伤。主条件F-oracle alpha是**逐帧标量**，不是逐像素oracle；全文更正。
5. 采用源数据/最新预测共同时刻、项目11px Gaussian SSIM与[0,1] MSE；PSNR逐帧均值、pooled PSNR不得混用。聚合参考/非参考/完整、公共目标frame%5!=0；L5/10/20参考数540/270/135，非参考2160/2430/2565，公共目标2160，完整2700；以同一场景配对bootstrap 5000次seed=20261213。核对三个集合的MSE/SSIM加权恒等、paired absolute PSNR与对应汇总表一致（包括非参考和公共目标）、CI独立复算、I0无限胜率、比较的共同有限样本数。用实际mask与独立人工小样本单测，禁止自证同一错误。
6. 保留前次经验证的主要数值与负结果，标注哪些是统计标签/绝对值修正、哪些是T修复带来的真实结果变化。门控之前的原始H0应回归；原B0/B1/B2/B3/F2/H6/I0等未改预测的结果数值应一致或明确浮点差。修复图和报告中受影响的字段。补充按场景计算时序差分误差若能从合法预测帧取得（不因缺失延误P0核心）；没有时序指标时标deferred、不声称更稳定。

## 4. P0-C：将数字中值滤波纳入公平的正式基线

- 纯数字B2必须保留，B3（全帧数字接收+与H6相同的3×3中值滤波）提升为**正式强基线**；不能再只拿混合恢复与原始数字对比，不能用GT/模拟帧辅助纯数字处理。B3基线须与混合候选使用相同GT测试身份、相同数字码率/衰减、有效帧掩码、指标及样本数。H6只在合法K使用相同逐帧滤波、在A使用PRAF；独立纯模拟 raw/SFP（B0/B1）保留。
- 当前90 dB数字1/2/3/4 Mbps的B2 pooled PSNR=29.035/19.884/17.361/15.510；B3=27.388/26.744/26.002/24.823。3 Mbps L5/L10/L20 的H4=25.439/24.872/24.242；B3=26.002。4 Mbps/90 L10 H4=24.505 vs B3=24.823。不要将这些差距消失或假设新方案一定超过B3。
- 主表画质PSNR/SSIM及配对CI，同时给参考比例，说明300 kSPS模拟固定，1/2/4 Mbps为不同数字设计点，不是对应100/200/400/500 kSPS采样率的严格匹配实验。数字参考占L的1/L，并不等于总时频资源节省(1−1/L)。现阶段不要求新硬件采集；实际帧时长/占用带宽统一方法、完整画质—资源曲线是P1后续依赖，不把payload估计等同于实测空口时长或能耗，也不声称已证明等资源优势。
- 对同一数字条件另列接收端自适应处理B4（见P0-D），作为新公平数字基线；混合H7只对K使用完全相同的B4处理方法。若用接收侧元数据/已有码率选择模式，纯数字与混合双方获得相同信息；若以后加入时序数字去噪，明确其合法数字帧时间窗口及资源/延迟，不将A位置数字帧借给混合。
- 检查论文动机：已有证据支持混合在受损参考下能恢复非参考帧、减少数字参考数，但不是数字链路画质普遍较差；B3强于已有混合，本轮如实报告。90 dB为已测压力工况，不等同系统能力边界。

## 5. P0-D：可靠性自适应数字去噪，优先保护较高质量数字参考

当前全局中值核由3 Mbps/90验证集选取，在1 Mbps/90反而造成−1.647 dB的纯数字全帧损失。目标是选择何时保持raw、何时中值滤波，不能用test GT或test结果决定阈值。

- D-id：不处理 D；D-med：3×3中值（可在val含identity、3/5/7核做有限候选）；D-select：一个轻量接收端可部署规则或线性模型，输出原图或中值、或软融合 `D_q=(1−beta)D+beta Median3(D)`，beta∈[0,1]。优先比较低开销的配置级选择（码率可见）与逐帧接收图像/解调诊断自适应。配置级选择只能用既定可观测配置和val，不用真实衰减/GT当运行时未知的输入。
- 使用合法已采集1/2/3/4 Mbps/90的val场景216–242（上一轮只构建3 Mbps val，需只读导入其余三档已有原图和JSON并核对身份/哈希；可用2/3/4 Mbps/85数字val及明确标记的观测无误码 GT proxy作独立鲁棒性诊断，但没有85 dB模拟，不得构造假混合85 dB）。在val比较raw与median后冻结配置级策略。逐帧策略输入可采用 frame_correlation、行同步预测/填充统计、图像与其median的鲁棒残差、局部脉冲比例、边缘密度/图像结构、实际bit_rate；LLR/SNR若未实际保存就不使用。对于更稳健的轻量训练，用train 000–215的成对真实图像GT构造raw/median MSE差或最优beta监督，val选型；或像上一轮一样在val以场景分组CV拟合轻模型，记录折内选参、out-of-fold及冻结模型。严格不读取test标签、真实BER（由GT计算）、test SSIM或真实衰减作为可观测质量。原图质量高时保守identity，异常强时尝试median；缺失诊断字段有明确fallback. 不硬编码基于此次test结果的1M raw/其他median为已验证部署策略。
- 数字-only B4：在每个合法纯数字帧独立应用D-select；混合H7：仅参考位置应用同一D-select，将K输出和所有PRAF参考输入同步替换，A沿用冻结网络。若需要以D-select为输入的PRAF gate与方案三融合，另列消融H8/H9；先完成B4/H7，不默认新retrain。在所有六配置逐条件与B2/B3/H0/H1/H6/H4(corrected)/I0比较；主要查看1 Mbps防止误伤、2–4 Mbps不丢已有去噪收益，并保持完整视频公平基线。
- 报告val候选与test各条件完整/参考/非参考PSNR、SSIM、MSE、beta分布或选择raw/median比例、相对B2/B3的负增益比例及场景级配对CI、运行时间。额外报告GT oracle选择raw vs median只作可改进空间诊断，绝不当部署结果。若自适应未取得增益，保留失败结果与最优固定val策略，不以test择优展示“最佳”。

## 6. P0交付与验收顺序

S0：新cache/run namespace，例如 `data/robust_reference_p0fix_20261219/`、`runs/robust_reference_p0fix_20261219/`，保留前轮。`--smoke`输出独立。固定源hash、权重hash、执行代码commit/脚本hash、val参数和输入mask。修复T及合成测试、统计小样本测试。虽上一轮日志14/14 PASS，新的测试必须覆盖此前未覆盖的中点及mask bug。
S1：复算已有统计（如逐帧dump可用，不需GPU）与原B3公平基线；主3M L10完成T修复、val重标定及H臂评估。
S2：D-select val校准后B4/H7主条件及六配置压力测试，重复全部重要统计；更新表/图/定性，包含高质量数字、最差增益、遮挡/边界。
S3：完成报告与提交。若R不改变或有效缓存可验证相同，不重复无意义推理；无法完成扩展配置则如实标partial/deferred。

防泄漏/可复现：延续K/A第一层mask、测试GT仅评分/诊断、同槽另一模态不可用。依赖已修复T的全部缓存/gate需重新建或明确hash等价; 正式loader建议启用hash检查，已有文件不得仅凭存在静默跳过（至少针对本轮新产物校验source/config/checkpoint与hash）。记录实际前向参数与接收字段、完整的输入/slot审计，T中点生产测试、各统计N及∞测试，保存可读非ignore日志。候选不能读取 test GT（即使原数据集保留clean也不要进候选forward），val校准与test评价明确分离。

归档：新README/完成状态（P0-A/B/C/D各pass/partial/deferred）、配置与实际命令、独立测试日志、源与缓存/执行代码hash、per_frame.csv.gz、per_scene.csv、full_video.csv、reference_only.csv、nonreference_only.csv、common_targets.csv、paired_ci.csv、gate_diagnostics.csv、restoration_ablation.csv、数字去噪选择及val校准/OOF证据、runtime.csv、figure_index+PDF/PNG及图注/样例manifest。特别给T-average/legacy/corrected定性中点与量化、H4−H6（模拟辅助）、B4−B2/B3与H7−H6、H7−B4（公平数字强基线）等对比，保留既有B3结果、所有负结果、样本集合和时延限制。大数据/权重可按仓库惯例本地保留，不伪造证据。

**本轮只执行P0，不要求85 dB模拟采集、全面时频资源测量、像素门控新网络或大规模联合训练；此类工作待本轮修复结果核查后决定。仅在实验仓库对应分支提交，不同步主仓库。**
