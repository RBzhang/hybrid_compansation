# 2026-12-18 真实数字参考帧恢复与系统对照任务书（feat/analog-v3）

状态：**接收测量已完成；真实数字参考恢复及以下补充任务尚未执行**。仅在 `feat/analog-v3` 执行，不修改 main、hybrid_receive 或 Hybrid_video。基线 [f9e626b](https://github.com/RBzhang/hybrid_compansation/tree/f9e626bba2b571a8ab8f7304c2ef66b249888e0f)，沿用[上一轮 U1 任务](ATTENUATION_300KSPS_REVISION_TASKS_20261214.md)及[系统对照口径](SYSTEM_BASELINE_COMPARISON_20261211.md)。本任务优先解决真实数字参考的输入与对照，不默认新训练或改变网络结构。

## 1. 已完成接收测量与实验边界

固定接收分析证据：[hybrid_receive @ 4d5e36a](https://github.com/RBzhang/hybrid_receive/tree/4d5e36a047457e7751cb038b88f38a7dce433dc5)、[数字分析报告](https://github.com/RBzhang/hybrid_receive/blob/4d5e36a047457e7751cb038b88f38a7dce433dc5/DIGITAL_CAMPAIGN_ANALYSIS_REPORT.md)、[逐条件CSV](https://github.com/RBzhang/hybrid_receive/blob/4d5e36a047457e7751cb038b88f38a7dce433dc5/analysis/results/digital_campaign/condition_summary.csv)、[逐场景CSV](https://github.com/RBzhang/hybrid_receive/blob/4d5e36a047457e7751cb038b88f38a7dce433dc5/analysis/results/digital_campaign/scene_metrics.csv)、[IQ统计](https://github.com/RBzhang/hybrid_receive/blob/4d5e36a047457e7751cb038b88f38a7dce433dc5/analysis/results/digital_campaign/iq_summary.csv)。原始 BMP/JSON/FC32 不在 Git 中，应从既有本地 receivedImage 数据树只读导入。不得用汇总CSV或合成噪声代替实际数字图像。

统一使用非负附加衰减标签 A（A 越大信号越弱），不是绝对 SNR。用户确认：1 Mbps 在 A≤85 dB，2/3/4 Mbps 在 A≤80 dB 的实际测试期间未发现误码，所以未重复存储相同图像；不是这些条件未测试，也不是已归档完整无误码视频或无限可靠性证明。若没有尝试次数、测试比特数和日志，不报告 BER 上界或 PER。对这些条件允许用 GT 作为**观测无误码条件的理想像素代理**，单独标记 `observed_error_free_gt_proxy`，不得与已保存的真实数字帧混称或伪造接收记录。

七个已保存的数字条件各含270场景×100帧，共189,000对 BMP/JSON 与 GT：

| 码率 | A (dB) | 平均逐帧PSNR (dB) | SSIM | 解码像素比特差异 (%) | 行同步异常帧 (%) |
|---|---:|---:|---:|---:|---:|
| 1 Mbps | 90 | 28.98 | .8828 | .3658 | 0 |
| 2 Mbps | 85 | 43.45 | .9950 | .0146 | 0 |
| 2 Mbps | 90 | 19.85 | .5033 | 2.9997 | 3.22 |
| 3 Mbps | 85 | 35.08 | .9674 | .0952 | .033 |
| 3 Mbps | 90 | 17.51 | .3853 | 5.1538 | 11.28 |
| 4 Mbps | 85 | 28.42 | .8594 | .4738 | 1.16 |
| 4 Mbps | 90 | 15.53 | .2943 | 8.1902 | 74.47 |

同一场景85→90 dB，2/3/4 Mbps SSIM分别降低 .4917/.5821/.5650；4 Mbps/90 dB平均1.485条预测行/帧。七组中完全一致帧比例均为0，不表示全部帧不可用或丢失。比特差异按解码BMP与GT按位异或计算，不等于原始PHY BER；无CRC且仅有成功保存图像，行同步异常不等于整帧失败。PSNR是逐帧算术均值，不与 pooled PSNR 混用。数字选定REDS的120张与固定配对测试图60张均与GT一致，但无衰减标签，不可指称85/90 dB下均无误码。原报告场景bootstrap按270场景重采样。

**系统动机的修正**：数字方式在良好信道下可以接近无损，强衰减下出现快速增大的脉冲/比特错误及行结构失真；模拟方式有固定低通、非对称记忆和灰度偏置，弱信号时也有结构化扰动。不要声称数字帧有误码就完全不可读、模拟画质在弱信道总是更好、或已测到压缩数字视频的解码崩溃。混合方案要用真实数据证明失真互补、画质与资源权衡。

### 1.1 直接的90 dB模拟/数字对照

模拟来源：[300 kSPS衰减报告](https://github.com/RBzhang/hybrid_receive/blob/4d5e36a047457e7751cb038b88f38a7dce433dc5/ATTENUATION_300KSPS_ANALYSIS_REPORT.md)、[逐场景指标](https://github.com/RBzhang/hybrid_receive/blob/4d5e36a047457e7751cb038b88f38a7dce433dc5/analysis/results/attenuation_300ksps/scene_mean_metrics.csv)。同GT的270场景且指标实现一致（7×7有效窗口SSIM），300 kSPS模拟对比3 Mbps数字：

| 指标 | 模拟 | 数字 |
|---|---:|---:|
| 平均逐帧PSNR (dB) | 18.083 | 17.513 |
| 平均SSIM | .30891 | .38527 |
| MAE（8-bit灰度） | 24.3466 | 12.6660 |
| 高频RMSE（8×8低通残差，灰度级） | 27.7877 | 33.1337 |

从两份逐场景CSV按scene配对复算：全270场景数字SSIM−模拟SSIM为+.076360，223/270场景数字更高，场景bootstrap 95%区间约[.06761,.08536]。仅正式测试场景243–269时模拟/数字SSIM=.30710/.36946，差+.06236（23/27场景更高）。上述为成功保存帧的描述性原始图像对比；两个批次实际增益/采集配置未统一核验，且像素等效码率不同，不是严格等预算比较。禁止将全270场景原始图像均值与仅27测试场景U1融合结果直接相减。测试复评时统一指标及共同身份。

### 1.2 硬件受限的实际速率映射

8-bit灰度320×240，板卡时钟限制，不能配置100–500 kSPS×8的全部精确数字码率，故明确采用：

| 模拟像素率 (kSPS) | 对应8-bit payload速率 (Mbps) | 实测数字码率 (Mbps) | 名义有效载荷速率差 |
|---:|---:|---:|---:|
| 100 | .8 | 1 | +25% |
| 200 | 1.6 | 2 | +25% |
| 300 | 2.4 | 3 | +25% |
| 400 | 3.2 | 4 | +25% |
| 500 | 4.0 | 4 | 0% |

两档400/500共享同一4 Mbps真实数字图像，跨条件不视为独立数字采集。不是等空口时长或严格等速率，数字IQ采样率不是数字码率。1–4 Mbps选择REDS的检出基带调制OBW95中位约1.256/2.512/3.756/5.018 MHz，约1.25×R_b，使用50/100/150/200 kHz IF下变频；模拟300 kSPS低衰减约22.93 kHz，但载波notch、噪底估计、积分范围、采样率及padding不同，先统一带宽定义和传输时长再比较时频资源。不得将数字payload减少直接解释成总资源或能耗节省。

## 2. P0-A：导入真实数字源、缓存隔离与无泄漏验收

- 本地原始目录 `receivedImage/digital_REDS/digital_{1,2,3,4}Mbps_90dB`，85 dB为 `digital_2Mbps_85dB`、`digital_3Mbps_85dB`、`digital_4Mbps_85`（无dB后缀）。GT为 `GT_320x240/<scene>/<frame>.png`；同相对路径BMP/JSON配对，不做最近图像匹配。检查形状240×320、uint8灰度、场景/帧ID、bit_rate、帧同步及预测行字段，记录缺失、重复、补采和来源标记。原始数据只读，缺失不以GT填补。
- 固定原训练/验证/测试划分000–215／216–242／243–269，正式仅27测试场景×100帧；优先导入90 dB三种参考码率1/2/3 Mbps，4 Mbps为扩展高错率压力诊断。没有对应85 dB模拟测试图时不得用90/80模拟帧冒充85 dB组合。
- 保持U1 SFP raw 24k选择的best.pt（`runs/attenuation_300ksps_20261213/u1_sfp_24k/best.pt`）、PRAF EMA 52k（`…/u1_praf_ssim/best_ema.pt`）及其实际SHA-256、SFP元数据固定训练L10、PRAF按当前测试L。继承6邻居+2参考、base64、已有预处理/对齐。先在2个指定测试场景做smoke检查，正式用明确scene_list=243…269，不能使用前27场景代替。
- 参考缓存使用独立namespace（建议 `data/real_digital_reference_20261218/`，按analog condition、digital rate、A、L、source kind、checkpoint/flow参数分片）。允许复用经核验的teacher-only模拟先验及纯模拟邻居warp；**必须从实际数字BMP重新生成所有数字派生槽及所有涉及该参考的估流/warp**，包括命中参考时刻的邻居槽。不得将历史GT对齐缓存换掉像素却保留GT估流；不得将合法数字源的原始GT或参考位置GT写入先验、目标、模拟邻居或非参考时刻。GT仅评价、理想臂及明确标注的无误码代理臂。
- 对每个目标和八槽导出source frame、source kind、真实BMP hash、flow target/source、缓存身份、valid/mask、边界padding/尾部hold-last；检查同一参考源在所有派生槽一致。原先的 `revision_prepare_u1_test_cache.py` 和 `revision_test_cache_builder.py` 是参考实现，不假定其已经支持真实数字输入；先增加实际参数/读写路径并验证--help。
- 自动化验收至少包括全GT理想臂回归、同源真实参考、非参考身份隔离、切换码率/L/源不会复用旧GT缓存、缺失/重复/错误码率拒绝、边界/尾部及邻居碰撞。对独立抽样BMP、估流及warp进行复算；审计完整、无GT泄漏才正式运行。记录原始路径manifest及hash、实际权重、代码commit、命令、覆盖、输出hash。不得修改或覆盖旧权重、先验、缓存、结果和上游原始数据。

## 3. P0-B：先完成已有90 dB数据的固定权重系统级恢复

主条件：`att_r300_a090` 与匹配3 Mbps/90 dB。先 L10，再相同权重 L5/20；不重训。低码率参考1/2 Mbps是**额外不同数字速率的参考设计点**，不假装原速率配对；4 Mbps用于可选强退化压力诊断。记录实际码率及帧长/时长，不把低码率参考等同于相同空口预算。

六臂共同完整时刻（每配置27×100=2700）：

| 方法 | 参考位置输出 | 非参考位置输出 |
|---|---|---|
| Pure Analog (Raw) | 真实模拟BMP | 真实模拟BMP |
| Analog + SFP | teacher-only SFP | teacher-only SFP |
| Pure Digital (Measured) | 同码率真实数字BMP | 同码率真实数字BMP |
| Hybrid (Measured Ref) | 同码率真实数字BMP | U1由真实数字参考及模拟输入恢复 |
| Hybrid (Ideal Ref) | 合法GT | U1由合法GT参考及相同模拟输入恢复 |
| Ideal Digital (GT) | GT | GT |

L=5/10/20 分别540/270/135个参考位置、2160/2430/2565个非参考目标（帧0…99，核对合法调度及尾部）。所有臂以共同完整身份比较，并单列非参考目标评价；跨L严格公共非参考集合frame%5≠0（2160个）。Hybrid (Measured Ref) 的完整视频参考位置必须使用实际数字BMP，不能用SSIM=1或GT替代。先复现理想参考U1档内L10历史PRAF约26.81 dB，必要时查验SSIM/MSE实现及权重身份，记录出现的实际差异，不人为调整匹配。

- 统一7×7有效窗口SSIM或明确与既有恢复评估实现的差异并在相同代码重算所有臂；报告每帧PSNR、SSIM、归一化MSE、pooled PSNR（−10log10(mean MSE)）、Q25=PSNR≥25且SSIM≥.90、Q30=PSNR≥30且SSIM≥.95、时序差分误差。无损PSNR=∞，JSON使用null及is_lossless标记，不能人为设100 dB；不平均无限PSNR。完整视频采用真实输出聚合，不能把参考PSNR与模拟PSNR平均代替pooled指标。
- 对固定L、相同码率报告真实参考相对理想参考的质量损失、真实Hybrid对Raw/SFP/Measured Digital增益，27场景共同配对bootstrap 5000次固定seed、CI、逐场景胜率；跨L采用公共目标并另报完整视频。相同图像重复用于多个系统或码率映射不算独立样本。
- 对参考质量按真实源frame的SSIM/误差、行同步诊断分层；定性图按预设中位/低收益及同步异常样本展示GT、Raw、SFP、Measured Digital、Hybrid真实参考、Hybrid理想参考和局部放大，记录场景帧、L、参考身份、ROI，禁止挑选只展示获益样本。绘制画质–衰减、参考码率、参考比例，主对照完整视频，低码率参考作为独立资源权衡臂。
- 本轮是**独立实际模拟/数字接收样本的离线组合**；原始尝试及失败帧未完整保存时，只报告成功匹配图像画质。不能推断实时混合调度、PER、系统交付率、整体带宽或功耗。实际数字帧在良好信道确曾无误码的条件，可明示采用GT代理；另保留Ideal Digital数学上界。

## 4. P1：扩展采集与接收分析依赖（不在本仓库实施硬件采集）

| 优先级 | 待办 | 恢复实验用途 |
|---|---|---|
| P0 | 300 kSPS模拟85 dB，先采匹配测试场景243–269×100帧，资源允许再补训练/验证及全270场景 | 与3 Mbps/85 dB真实数字参考配对；新增固定权重条件，非U1已有训练条件 |
| P1 | 100/200/400/500 kSPS模拟90 dB，同27场景优先 | 分别对应1/2/4/4 Mbps，形成同衰减跨速率五档比较 |
| P1 | 82/87/92/95 dB少量数字试探（按速率实际退化区间选择） | 可选质量转折/同步/失效诊断；不要求现阶段新增全量数字样本 |
| P1 | 补齐无误码条件的测试日志、每次ID/尝试次数/错误数及硬件配置（旧记录缺失则进行小样本复验） | 无需重存所有无误码GT相同图像；不能伪造旧日志或统计 |
| P1 | 接收侧8个bit-plane误码比例、帧质量CDF、按行同步分层/突发长度、时间一致性、统一模拟/数字DDC与OBW方法及实际帧长/时长 | 为真实失真增强和比较提供证据 |

新增模拟条件应明确条件ID、实际速率/衰减和U1元数据映射是否受支持；首先固定权重测试并标注未见条件，不静默使用其他速率/衰减标签，也不把不同批次合并为同一物理配置。现有无误码1 Mbps/85 dB以及2–4 Mbps/≤80 dB不需要继续全量存储。已有原五档速率族与300 kSPS衰减族并非完整交叉，不能视为同条件采集。

## 5. P1/P2：参考退化、可部署回退与按需训练

- 先从P0真实参考结果确定失效范围。如果真实参考降低PRAF画质至SFP以下，追加基于接收端可见信息（行同步、帧相关、预测行数、可用校验/置信度）的可靠性门控或SFP回退，参考完全失败则明确mask/回退，不得使用GT SSIM/误码作为在线决策；可另设GT oracle作为诊断上界。无CRC，不能以“已保存”推断无误码。阈值使用验证集/独立样本，不能在测试集调参后宣称盲测。
- 如确需数字图像去噪/真实参考退化感知训练，先冻结并归档P0，再用000–215真实数字训练帧和216–242验证，独立分支实验、同权重/同训练预算对照合成退化与真实退化；保护243–269测试。数字-only轻量去噪对照、低码率参考的实际发送代价、学习式reference-only/VFI、压缩数字基线等作为P1/P2，是否改模型由结果和验证决定，不默认新训练，不把未测试设置写成已证实结论。

## 6. 交付及验收

新结果放 `runs/real_digital_reference_20261218/`，提交脚本、README、configs/commands、source_manifest、data/weight/cache hash、slot_audit、单元测试日志、per_frame.csv.gz、per_scene.csv、per_condition.csv、full_video.csv、common_targets.csv、paired_ci.csv、figure_index与PDF/PNG/图注。源数据及大型权重/缓存保持本地；如清理缓存先保留完整可追溯证据。所有表注明scene范围、来源、方法、L、真实/代理标记、样本数、指标口径与缺失原因。验收清单逐项标pass/partial/deferred，不填预计画质为实验结果。

优先次序：P0-A导入/审计 → P0-B 90 dB 3 Mbps L10 → L5/20与1/2 Mbps参考码率敏感性 → 新采模拟条件 → 必要时退化处理/训练。**只在本实验仓库对应分支提交，不同步主仓库，待用户核查完成后再整合。**
