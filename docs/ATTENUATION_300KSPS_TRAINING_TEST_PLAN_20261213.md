# 300 kSPS 五档受控衰减：共享 SFP / PRAF 训练与测试任务书（2026-12-13）

状态：**待实施、待训练、待验收**。本文是实验要求，不是已完成的模型结果。仅使用 320×240、8-bit 灰度、蛇形扫描的新采集协议；不重新引入历史 320×180 顺序扫描数据或旧 main 分支的 PRAF-S 模型。

## 1. 固定证据和数据范围

- 接收分析仓库：[hybrid_receive @ 58a2025](https://github.com/RBzhang/hybrid_receive/tree/58a2025f2412ab2204bc31b920502340f212da26)，[正式报告](https://github.com/RBzhang/hybrid_receive/blob/58a2025f2412ab2204bc31b920502340f212da26/ATTENUATION_300KSPS_ANALYSIS_REPORT.md)。
- 接收侧逐帧指标、逐场景配对、空间残差、图案及 IQ 文件索引位于 `analysis/results/attenuation_300ksps/`，原始路径由 `analysis/attenuation_300_images.py` 定义。
- 本分支训练基线：[04eea6a](https://github.com/RBzhang/hybrid_compansation/tree/04eea6acdef1b711c8bab7dbcec49bcf897e7eb9)。沿用其 NAFNet、BurstK6、Farneback 和五档速率实验；不覆盖已有权重、缓存、训练报告或 main 分支。
- 论文仓库 Hybrid_video 不在本任务中写入结果；新实验全部核查通过后再同步。
- 本文 A=0/60/70/80/90 dB 指采集目录的正值衰减标签，对应用户记法 0/−60/−70/−80/−90 dB；不是实际无线 SNR 或绝对接收功率。300 kSPS 为图像像素/字节速率；IQ 5 MSPS、150 kHz IF。

### 1.1 已测现象及设计依据

| A (dB) | 全 270 场景 Raw PSNR (dB) | Raw SSIM (7×7) | 高频 RMSE (gray) | 时间差误差 (gray) | 恒灰相位圆周残差 SD (rad) | 恒灰幅度 CV |
|---:|---:|---:|---:|---:|---:|---:|
|0|21.043|0.5953|20.74|24.99|0.0065|0.0103|
|60|21.038|0.5943|20.75|25.02|0.0155|0.0144|
|70|20.999|0.5856|20.82|25.22|0.0441|0.0437|
|80|20.600|0.5177|21.55|27.16|0.1418|0.1381|
|90|18.083|0.3089|27.79|40.23|0.5111|0.3770|

上述是上游全量成功保存的接收图像分析，不是独立测试集的网络恢复指标；上游 SSIM 7×7 与恢复实验的 11 像素高斯窗不同，不得拼接。上游配对 PSNR 相对 A=0 的变化为 −0.005、−0.044、−0.443、−2.960 dB；80→90 dB 又降低 2.517 dB。横向相邻残差相关 0.640→0.765，行均值残差 SD 2.81→6.24 gray；暗部正偏、亮部负偏进一步增大；90 dB 梯度保留量 1.760 含噪声梯度，不代表细节恢复。90 dB 保留的 21 组 REDS IQ 中 4 组校准相位阶跃不单调。恒灰图条纹幅度 1.24→18.41 gray。检出 OBW95 22.93→13.98 kHz 受高频分量跌入噪底影响，不代表发射物理带宽变窄。

**训练含义（假设，须验证）**：0/60/70 为接近的低退化域，80 是过渡域，90 是重退化域；不能仅以标称衰减间距定义训练权重。真实退化同时包含固定带宽限制、相关噪声、行条纹、灰度非线性；不宜用独立 AWGN 替代新实测训练数据。先验证同一骨干共享训练，之后才考虑噪声/校准质量条件化或可靠性门控。不预设 PSNR 必须单调、不预设 90 dB 有多少可恢复信息。

## 2. P0 数据导入与审计（训练前硬门槛）

### 2.1 目录与身份

以用户本机 receivedImage 为只读根目录：
```
receivedImage/
  GT_320x240/<scene>/<frame>.png
  newsample/300KSPS_0dB/<scene>/<frame>.bmp + .json
  newsample/300KSPS_60dB/...
  newsample/300KSPS_70dB/...
  newsample/300KSPS_80dB/...
  newsample/300KSPS_90dB/...
  new_IQ_REDS_select/...
  new_IQ_test/...
```
以真实根目录为准，不假设盘符。五档各 27000 BMP/JSON，135000 记录，五档共享 27000 GT 相对路径。另有历史五档速率各 27000 记录，新旧合计 270000（前提是审计通过）。新旧 300 kSPS 及新 0 dB 不自动视为同一次采集，按 capture_id 区分。

建立唯一 condition_id（例如 orig_r100…orig_r500、att_r300_a000…a090），字段：
`condition_id, capture_id, pixel_rate_ksps, attenuation_db, scene_id, frame_id, split, gt_relpath, bmp_relpath, json_relpath, retransmitted_90db, valid_image, exclusion_reason`。
旧采集未标定衰减应为 null，不伪装成新 0 dB。不得将衰减传给原 RATE_TO_INDEX 或将 60/70/80/90 当速率；所有新档实际 rate=300。

逐档断言 GT/BMP/JSON 一一对应，270 场景各 100 帧；帧序按数值及真实路径验证，不能依据 MSE 最近邻重配；尺寸 320×240、pixel_rate_hz=300000、frame_byte_slots=100000、scan_order=serpentine；正确读取已解码 BMP，不再次蛇形重排。校验原有速率数据 GT 对应路径、灰度预处理和内容 hash；不一致立即停止合并并生成差异报告。保存逐文件或可复核的 hash manifest、缺失/重复/异常列表、元数据字段可用性。禁止改写原数据。

### 2.2 固定场景划分

| split | scene | 每档全帧 | 新五档全帧 | 新旧十条件全帧 |
|---|---|---:|---:|---:|
| train |000–215|21600|108000|216000|
| val |216–242|2700|13500|27000|
| test |243–269|2700|13500|27000|

保持所有条件同源场景隔离。训练、验证、测试源场景交集必须为空；所有条件共享划分。全帧 SFP 可使用训练 split 所有 100 帧（若与旧训练仅非参考帧口径对比，另报告同预算、同掩码对照，禁止混称）。PRAF L=10 每档 19440/2430/2430 非参考目标；L=5/20 测试每档 2160/2565。不同 L 共同目标为 L=5 非参考位置，每档2160；五档10800，十条件21600。各自完整目标与公共目标单独统计。原测试场景已用于历史结果，新的独立采集条件可作协议内 held-out scene 测试，不宣称完全未曾观察的盲测。

### 2.3 补采和 IQ 排除

- 90 dB 全量目录有 275 条补采/重发（V1 273、V2 2），使用 [来源清单](https://github.com/RBzhang/hybrid_receive/blob/58a2025f2412ab2204bc31b920502340f212da26/analysis/300KSPS_90dB_retransmission_sources.csv) 标记并统计分 split 数量。主质量实验可用经审计后的完整成功保存集合，不把补采数/27000 当丢帧率。
- 敏感性：在测试报告中对五档同步排除相同的补采源身份后重算配对指标；若排除目标的邻居/参考依然来自补采，标记并另报严格窗口排除（包括相关合法参考位置或模拟派生槽，按实际源身份）；不能暗示这是补采前的原始传输。主训练是否使用补采样本固定在 manifest 中；若进行训练排除消融须另建运行，不在测试后调参。
- 选定 REDS IQ 90 dB 第2次的11组（0000–0010）整批排除，不进监督训练、条件统计拟合、图像或频谱分析。其余未可靠配对的 0000 仅可作经上游允许的无标签 IQ 诊断，不用于监督。全部229组清点、218组纳入 IQ、REDS 141 组 IQ、0–80 dB 各30/90 dB 20 张可靠配对自然图；测试图77组IQ。选定自然图及测试图都不并入本轮主训练数据，也不作为独立测试样本扩大 n；若后续需要利用须明确其源场景和角色。
- 原始 IQ 未全量保存；不能用 218 组 IQ 的统计冒充 135000 帧逐帧特征。未记录失败尝试、绝对天线端功率、独立增益标定，不报告实际 PER、交付率、灵敏度或绝对 SNR。

## 3. 代码改造要求（不改变旧入口默认行为）

建议新增独立模块或 `--dataset multi_channel` 分支，保持既有 analog / xiph 路径可复现。
- 新建 condition registry / manifest 及构建缓存脚本；dataset records 以 (scene, condition_id, frame) 索引。缓存如 `data/multi_channel_cache/noisy_att_r300_a090.npy`，clean 共享。真实 rate 传入既有元数据和位置平面。
- `analog_data.py` 当前 RATES 仅含100…500，META_DIM=12；在新数据层使用真实 rate，第一轮不改 META_DIM 或网络输入通道。SFP/PRAF 先不接收 A 或 IQ 信息，A 只用于采样/报告。
- `train_analog.py` 增加条件/批次均衡 sampler 和按 condition_id 的验证聚合；完整验证覆盖全部指定条件。当前 DataLoader shuffle=False 验证、记录顺序为 scene→rate→frame，历史 val_batches=200 的截断可能偏向前部场景，不能作为新模型的正式模型选择。若需快速验证，固定每条件、每验证场景等量的预注册目标；正式 checkpoint 选择统一全帧或固定分层子集并最终全验证。
- 迁移初始化新增独立 init-checkpoint，仅加载匹配模型参数（明确 EMA/raw），重置 optimizer/scheduler/step/EMA/best score；现有 resume 恢复旧训练状态，只用于同一 run 续训。记录 checkpoint hash、源训练集合、权重类型、seed、配置及代码 commit。
- SFP evaluator 支持 include_keys / 全时刻推理；PRAF evaluator 按 L 与 condition 记录实际目标身份、源参考身份、mask、prior/flow 来源、per-frame 指标。适配现有代码接口后给出真实可执行命令和 config；本文不伪造尚不存在的 CLI。
- 缓存使用 memmap 或分片；全新五档 uint8 单套图像约9.66 GiB，六邻居对齐缓存约57.94 GiB，每个 L 两数字槽约19.31 GiB；十条件对应翻倍，另计 GT/SFP/raw 和元数据。优先先建 L10，L5/20 延后按需生成；不把所有条件及 warped 全部预载入 RAM。缓存元数据含数据 manifest hash、SFP hash、offsets、flow 参数、L、源码 commit、完成标记，断点续作不得混入旧缓存。

## 4. P0 核心训练矩阵（先完成 A，再 U）

命名 R=历史五档速率，A=新五档衰减，U=新旧十个 capture-condition。所有模型仅使用各自 train split，验证使用 val，测试在训练方案冻结后一次正式评估。数字参考为理想 GT 固定周期，不是实际数字接收。

| ID | SFP 训练 | PRAF 训练及匹配 SFP | 用途 |
|---|---|---|---|
| R0 | 原已有 SFP24k | 原 PRAF52k EMA，重建新域缓存时用 R0 SFP | 固定权重跨信道诊断 |
| A1 | 新五档、scratch | 新五档、A1 SFP | 主要衰减共享基线 |
| A2 | R0 仅权重初始化，新五档 | R0 PRAF 仅权重初始化，A2 SFP | 迁移对照，资源允许则做；先比较 SFP |
| U1 | 新旧十条件共享 | 新旧十条件、U1 SFP | 最终统一模型候选 |

顺序：先 Raw/R0（验证与测试结果归档；不得用测试选策略）→A1 SFP→A1 缓存→A1 PRAF→U1。A2 可先在 val 上比较，训练预算/初始化如实报告；若用于选择最终模型只能依据 val，避免反复看测试调参。R0 在新域用其自身先验生成全新缓存，不能偷用已适配 SFP 的 prior。主结论必须比较同一条件下匹配的 SFP 与 PRAF；不能把跨域 R0 SFP 当作新模型唯一弱基线。

### 4.1 SFP

采用原 NAFNet base32（约1.679M），crop128、batch16、AdamW、weight decay 1e-4、seed1234。起始建议 12k steps LR2e-4（沿旧基础训练），续训至累计24k LR1e-4，HF=0.1、FFT=0.05（按旧 24k 配方记录各阶段实际 loss；基础阶段若不同须注明）。24k 后仅根据固定验证学习曲线决定累计36k/48k，减少 LR 至5e-5；建议每4k评估。主实验全时刻训练，报告与旧非参考训练预算差异；必要时匹配样本数/更新数对照。全帧推理所有100帧，不依赖 L。若沿用原 meta vector 的 GOP 字段，检查 NAFNet 是否实际使用；如果依赖，固定定义或按 L 重建，禁止不审计就跨 L 复用。

### 4.2 全帧先验与预对齐（P0 硬门槛）

每个 condition 对所有 train/val/test 帧以**对应固定 SFP、真实 noisy 输入**推理；不能使用 clean 初始化填洞。现有 build_analog_restored_cache.py 默认参考时刻写入 GT；新路径强制 teacher-only（等价 --keep-teacher），包括之后成为参考的时刻。记录逐位置覆盖、有效 mask、checkpoint hash、抽样独立复算（uint8 rounding 口径、允许至多1 LSB 的数值差需报告）、所有未写入位置必须报错。

Farneback flow scale=0.5，六邻居 offsets=(-3,-2,-1,1,2,3)，以目标 SFP 估流。邻居 warp 仅取 teacher-only SFP；每个 L 单独建立数字参考 warp（数字源为当前 L 合法参考时刻 GT），loader 在邻居命中合法数字参考时替换为同一源的已对齐数字槽。首尾 clamp、未来参考无效时的重复及标志沿旧协议并记录；无未来参考不是实测未来帧。不得将 L5 的 GT 写入 L10/20 模拟位置。数字源替换消融或数字参考退化需同时影响所有派生槽；若做源级估流诊断，应重新估流并区分 clean-flow oracle。

对每个 L、每档验证目标/六邻居/双数字槽来源，特别检查 L5 reference→L10/20 nonreference、尾部和重复边界。审计逐条输出可机器验证，任何非参考 GT 进入 target prior、模拟邻居或其估流路径即阻断训练/发布。GT 作为监督和合法数字参考允许，不能用 GT 相等的像素数单独证明无泄漏。

### 4.3 PRAF

复用 burstk base64（约6.587M），六邻居+双数字参考、五个速率/版式平面、原15通道早融合与残差骨干。训练 L10，batch3、crop160、AdamW weight decay1e-4、LR2e-4、48k steps、EMA0.999 从1000起；再累计52k（4k）LR5e-5、SSIM=0.3，HF=0.1、FFT=0.05。原 config 固定证据：
`runs/analog_nafnet_24k_fft_v1/config.json`，
`runs/analog_burstk6_base64_48k_v1/config.json`，
`runs/analog_burstk6_base64_48k_ssim_v1/config.json`。
训练预算起点，不保证收敛；比较同预算模型、记录每档学习曲线和训练时间，若继续训练仅由 val 触发。正式报告 EMA 权重选择，记录 raw/EMA 不混用；不因单一测试衰减调整损失。第一轮只训练 clean digital reference，不启用 key-degrade 或改变骨干；原 PRAF-DA 保留为独立参考失真实验，不与模拟信道衰减混淆。

### 4.4 条件采样与验证

A1 五档等权20%为主基线；每次按 condition→scene→frame→crop 采样，batch3 不必强制每 batch 五档，保证固定窗口/epoch 的条件访问频率并导出日志。U1 原速率族50%、新衰减族50%，族内均分，各条件10%，避免重复 GT 或新增档数改变族权重。均衡的是 condition，不是把同源帧视作独立统计样本。
按条件等权 val PSNR 选择主 checkpoint，同时报告逐档 PSNR/SSIM/Q25、90 dB 和0/60/70 平均，U1 还报原速率族均值。保留最优与最后 checkpoint，不按测试选择；若低衰减性能被牺牲，先查训练冲突与匹配先验，而非无依据增大容量。
P1 可增加退化域均衡采样（低域 0/60/70 共1/3、80 1/3、90 1/3，低域各1/9），同等训练更新数、同样 val 规则，与等档位方案比较；若出现冲突，使用验证 Pareto 结果选择，不声称困难加权必然更优。

## 5. P0 测试：主结果、固定权重基线和完整视频

### 5.1 同帧主结果（L10）

R0、A1、U1 在新五档及原五档全部测试，使用各自匹配 SFP 及合法参考缓存。原速率 R0 结果作为回归基准，新增模型不得直接覆盖。每档 2430 非参考目标，共五档12150，十条件24300。导出 Raw、匹配 SFP、PRAF 的逐帧 PSNR、SSIM（11 像素高斯窗、sigma1.5、像素[0,1]）、MSE、MAE、Q25/Q30、paired gain、胜率、逐场景增益。另用上游 7×7 口径在测试 subset 复算 Raw，核对数据身份，不能要求其等于全270场景汇总。对于上游 0–70 接近的结论，报告置信区间和实际效应，不宣称统计不显著或等效。

### 5.2 数字比例、完整系统与参考-only

- 固定同一权重、同一匹配 SFP，L5/10/20 各自完整非参考集及公共 L5 非参考集评价，生成 A×参考比例 5/10/20% 矩阵及达标率图。不重复训练三套 L 模型作为主要结果；如训练 L10 对 L5/20 泛化差再加独立对照。
- 每档 2700 完整时刻：Pure Analog=真实 Raw；Analog+SFP=所有时刻真实输入的 SFP；Hybrid=参考位置GT+非参考 PRAF；Ideal Digital=全部 GT。GT SSIM1、MSE0、PSNR∞。平均逐帧 PSNR 与 pooled PSNR=-10log10(mean MSE) 区分。L5/10/20 每100帧未压缩数字载荷分别1500/750/375 KiB（全数字7500 KiB），不是总空口占用或真实数字交付率。完整视频是离线组合成功保存数据。
- 每档额外报告仅参考 hold-last / 双向线性插值（尾部退化为 hold-last），同 L、同参考身份、同目标；90 dB 必须与之对比，以区分真正利用模拟观测与仅由数字参考重建。条件允许时补充同输入 RIFE 或其他学习式插帧基线（不声称简单插值是最优）。P1 对模拟目标/邻居的信息贡献做固定权重源级替换诊断，并训练参考-only对照（同训练预算），不可简单用全零输入的分布外结果当作最优无模拟基线。
- 定性图按 val 预注册规则或全测试收益分位选择固定源帧，展示所有条件同一 GT；至少正常、中位、低收益/失败、90 dB 高噪声样例，不按最大恢复收益挑图。

### 5.3 统计口径

以 27 共同测试场景为独立重采样单位，5000次 bootstrap、seed=20261213，跨条件总体 CI 同一场景索引联合重采样；场景等权、各条件等权，标明均值/分位；同帧匹配检查，完整集与非参考集分开。Q25=PSNR≥25 且 SSIM≥0.90；Q30=PSNR≥30 且 SSIM≥0.95。禁止把帧数/条件数当独立场景样本；不平滑、删除有效非单调档位。90 dB 补采敏感性按2.3报告。无完整尝试记录，不填接收成功率的虚构数值。

## 6. P1 针对分析的诊断与泛化（P0 成功后）

| ID | 任务 | 设计 |
|---|---|---|
| G1 | 未见中间衰减 | 0/60/80/90 train+val，70仅test；SFP/PRAF均排除70，缓存/拟合统计/权重选择也不接触70。|
| G2 | 未见极端衰减 | 0/60/70/80 train+val，90仅test；同样排除90；不得从A1/U1全条件权重初始化。|
| G3 | 更有区分度的中间域留出 | 若资源允许留80（0/60/70/90训练），70的Raw退化很弱，80留出更能检验过渡域。|
| D1 | 专用 SFP | 先选0、80、90三档，使用相同骨干与真实 train/val；明确每条件训练预算，必要时再补60/70。共享 vs 专用同帧配对；无大差距不训练五套PRAF。|
| D2 | 误差结构 | 分条件分析恢复前后横向/纵向残差相关、行均值误差 SD、灰度分箱偏差、低/高频RMSE、时间差误差；保持上游定义并对测试subset复算。观察90 dB是否存在残余条纹/纹理伪影。|
| D3 | 对齐可靠性 | 0/80/90 同场景比较原始目标估流 vs 先验目标估流 vs GT目标 oracle（诊断），以及前后向一致性、遮挡、先验误差与恢复收益。不能将相关关系作因果。|
| D4 | 质量条件化 | 仅当 A/U 共享结果显示冲突，再测试接收端可得 pilot_corr_min、freq_fit_residual 等 JSON 特征（字段及可用性先审计）或图像可估计噪声。仅 train 拟合归一化，val选择，test冻结；缺失掩码、去除 GT 派生特征。标称 A 仅作 oracle/实验诊断；IQ 统计不是逐帧可用输入。|
| D5 | 扰动增强 | 若90下性能不足，可从 train 的实测残差学习灰度依赖、相关行误差/噪声的增强，需独立验证、与无增强对照；禁止从 val/test 残差拟合，不能用合成替代实测结论。|

G1/G2 优先保证严格留出，不一定都要在论文正文出现。训练和验证不使用被留出档位，也不根据该档 Raw/恢复标签拟合模型或条件归一化。现有报告已观察全量 Raw，故此为预先规定的训练条件留出，不声称完全盲测。额外可做 0/70/90 三档训练、60/80留出，作为减少训练条件的诊断，不替代全条件主模型。90 dB 高噪声可能使先验对齐失效，若结果不佳，优先 D3、D4，暂不扩大网络/引入MoE。

## 7. 交付物与验收

在 `runs/attenuation_300ksps_20261213/` 或固定同名任务目录组织（新输出，不覆盖历史）：
```
manifest.json                  # source commits, dataset hashes, actual conditions, splits, counts
audit/dataset_audit.json       # GT identity, scene separation, completeness, retransmission
audit/cache_provenance.json    # coverage, SFP hash, all L/slot sources, reproducibility
configs/                       # per run full effective configs + executable commands
checkpoints_index.csv          # model, source, hash, best step, validation metric, raw/EMA
training_curves/               # per-condition val curves, sampler counts, compute time
metrics/per_frame.csv.gz       # condition, scene, frame, split, L, model, method, metrics
metrics/per_condition.csv      # nonreference/full/common subsets explicitly
metrics/per_scene.csv
metrics/paired_ci.csv
metrics/retransmission_sensitivity.csv
metrics/generalization.csv     # only if run
figures/                       # PDF + PNG; numeric x-axis A, separate measured conditions
README.md                      # runs executed, failures, limitations, exact reproduction
```
大型权重/缓存/原始图像保持本地，Git 中提供索引、SHA256、配置和必要可复现统计；不提交本地绝对路径的秘密或大型临时文件。所有表图数据可由逐帧记录复算，模型源/权重、条件标签、split、L/掩码、实际样本数可追溯。建议另提交 `docs/ATTENUATION_300KSPS_TRAINING_RESULTS.md`，用 measured / deferred / failed 区分状态。

验收顺序：
1. P0 数据身份、补采及缓存审计全部通过；不完整数据应 fail closed，不自动填 GT。
2. A1 SFP 与 PRAF 独立训练，验证逐档覆盖，全帧测试，R0 同帧对照；未取得实测增益如实报告。
3. U1 统一模型完成两批测试；若性能明显折中，保留 A1/R0，不宣称统一模型无损替代。
4. L5/10/20、完整系统、参考-only、补采敏感性及场景 CI 复算；按实际表现选择进一步消融。
5. 交付完整结果报告和固定源提交，供论文仓库整合。待执行的 G/D 项不阻塞已经审计合格的核心实验，不把计划写作已完成结果。

**当前不要求重新采集更多衰减档位、不改变射频板卡、不训练旧顺序扫描模型，也不把模拟链路实验替代真实数字/无线闭环。**
