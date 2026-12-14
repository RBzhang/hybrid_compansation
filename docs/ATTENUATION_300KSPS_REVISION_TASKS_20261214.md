# 2026-12-14 第二轮验收与补充实验任务书：P0修复、U1统一模型及机制证据

状态：**待实施**。本任务不是已完成实验报告。以 [989b168](https://github.com/RBzhang/hybrid_compansation/tree/989b168aae2cf684a38b9644d144fd5ca282209c) 为基线，补充 [原任务书](ATTENUATION_300KSPS_TRAINING_TEST_PLAN_20261213.md) 和 [结果报告](ATTENUATION_300KSPS_TRAINING_RESULTS.md)。目标是关闭上次验收遗留问题，而非再扩大网络或采集规模。

## 0. 执行顺序与资源边界

- P0-A：先修报告、评价元数据、缓存构建与训练溯源代码；统计能从现有 dump 复算的部分立即完成。
- P0-B：使用现有 U1 权重补齐十条件 L=5/10/20、完整视频、公共目标及补采窗口审计。
- P1：模拟源贡献（尤其90 dB）、D2全测试场景、D3距离统计及有限估流诊断。
- P2：可选留出80 dB、严格匹配的专用SFP或学习式参考-only；不阻塞核心交付，不默认训练更多模型。
- 固定320×240、8-bit灰度、蛇形扫描，真实像素速率与采集批次独立索引；0/60/70/80/90 dB是正值附加衰减标签（对应0/−60/−70/−80/−90 dB），不是绝对SNR。旧五档与新五档不是完整笛卡尔积。
- 不改动main，不重新引入旧320×180协议，不覆盖旧权重、原始采集或已有结果。保持场景000–215训练、216–242验证、243–269测试。已观测过测试结果，新增分析称为固定权重补充评价，不称盲测。
- 参考缓存已经删除约540 GiB；不要一次重建全270场景、全部模型和全部L。优先实现明确的测试场景索引、按条件分片或在线估流；用完且归档完整证据后才能删除。现有构建器 --scenes 27 代表前27场景而非测试集，**不得用它假装构建243–269**。所有命令均以实际实现的 --help 为准；本文提出的新参数须实现后才可调用。

## 1. P0-A1：修正数值、术语和结论（无需GPU）

修改 docs/ATTENUATION_300KSPS_TRAINING_RESULTS.md、运行目录README、相关表和图注；原CSV/JSON保留，建立自动从机器结果重生成表格的检查。

| 项目 | 修正值或要求 |
|---|---|
| A1 L5/10/20五档PRAF均值 | 31.2792 / 29.8484 / 28.4904 dB |
| U1 L5/10/20新五档均值 | 31.2096 / 29.7737 / 28.4114 dB |
| U1−A1 | −0.0696 / −0.0748 / −0.0789 dB；不是正增益 |
| A1 L10参考-only对照的PRAF | SSIM约0.8997，Q25约60.30%，原0.928/80.3%为0 dB单档 |
| U1 L10逐帧PRAF>SFP | 原100 kSPS 99.9588%，其余条件100%；270/270指场景–条件平均增益为正 |
| 定性样本 | 按绝对PSNR第5百分位选的是低质量样本；低收益需按PRAF−匹配SFP另选 |
| D1 | 专用12k无FFT、共享24k含FFT；每档名义采样预算不同，非严格等配方 |
| G1/G2 | 同骨干、seed、名义更新预算；A1验证SFP/PRAF每档400/300，G1/G2为200/200；不可称除留出档外完全一致 |
| D3 | GT目标Farneback不是完美流；仅替换数字参考估流，实测+0.330 dB（90档+0.875），不构成估流上限 |
| D2 | 4个固定测试场景，每档360帧；单帧和融合均能改善低/高频，不声称高频只由数字参考提供 |
| 存储 | 核查归档前后hash与重建命令；已删数组不能声称已独立重新读取验收 |

D3报告FB比例按 metrics/alignment_a1.json 修正：
| A | noisy | prior | clean |
|---:|---:|---:|---:|
|0|36.09%|34.38%|34.12%|
|80|36.08%|34.89%|34.12%|
|90|36.63%|37.01%|34.12%|

源码 FB mean 为两分量绝对值的元素均值；fraction 为每像素两分量绝对值之和>1 pixel的比例，不是标准L2端点误差。报告参考距离1–9帧（每档每距离76对，共684对）；同一目标的前后参考重复使用其融合增益，Pearson r约0.54–0.59只是参考对级相关，不能当独立帧统计或因果。尤其90 dB prior的FB一致性并未优于noisy，但对齐参考PSNR更高。

G2留出90 dB的PRAF=23.9572、SFP=20.4270，仍有+3.5302 dB场景CI[3.2261,3.8409]，Q25=0并非无恢复收益或无线接收失败。G1留出70 dB=30.6522，较A1下降0.1588；G2留出90较A1下降2.7465。仅支持已测两个留出条件。U1与A1小差异不构成统计等效，且0 dB逐档差约−0.203 dB，不能说全部逐档均在±0.14 dB以内。

验收：为所有数值表注明source file、model hash、L、样本数、单位、聚合；自动核对均值，避免人工抄录。修复后的报告与原始机器结果不冲突。

## 2. P0-A2：固定SFP元数据（无需重训）

问题位置：evaluate_multi_channel.py 当前直接 SFP(noisy, meta=meta) 使用测试L；multi_channel_data.py 的 _metadata 根据 self.gop 构造12维向量，而 AnalogNAFNet 的FiLM实际读取元数据。先验构建固定训练L。R0 SFP训练L5；A1/U1/G1/G2 SFP训练L10。

具体做法：
1. 将元数据构造重构成共享纯函数，例如 build_metadata(condition_id, frame, gop)，保留原12维语义、顺序、速率/位置编码与尾部标志。dataset 分别提供 meta（PRAF测试L）和 sfp_meta（SFP checkpoint固定L），不得修改PRAF meta。新增 --sfp-meta-gop（建议名称）并优先从checkpoint有效config/先验summary推断；若不一致或不可确定则报错，不默默默认测试L。
2. evaluate_multi_channel.py 对SFP直接推理使用 sfp_meta；PRAF仍使用meta、匹配的teacher-only prior和当前L的合法参考。完整视频 SFP、reference-only 比较、误差结构分析、历史相关评价脚本也要检查同一规则。禁止通过改写SFP训练L或将GT填入prior使数值对齐。
3. 在同一条件与源帧上，L5/10/20的SFP输出应与固定meta的独立前向一致（浮点容差明确）；量化后与保存的uint8 prior独立抽样复算误差≤1 LSB，若有精度差异报告。全时刻包含数字参考位置，所有prior均源自noisy。
4. 仅需SFP前向及逐帧统计重算，不必为此重训PRAF。对A1/U1新族L5/20、R0新族L10修正SFP及配对增益；对U1 L10及G1/G2 L10作回归检查。旧PRAF dump若权重、输入来源和源身份完全一致，可按(condition,scene,frame,L)与新SFP dump严格一一join；无证据则重新推理PRAF。生成新后缀输出，禁止覆盖原始dump。重新计算PSNR/SSIM/MSE/Q25/Q30/完整系统与CI；不要把跨密度SFP的各自目标均值差当同帧差。

验收：至少每模型每条件抽20帧，包含0、1、L−1、L、尾部、L5合法参考但L10/20非参考的帧；输出 sfp_metadata_audit.json（两个GOP、meta向量、checkpoint hash、prior hash、误差）；证明同一源帧SFP不因测试L改变。

## 3. P0-A3：缓存与训练溯源修复

### 3.1 构建器增量合并与安全复用
build_multi_channel_warped_cache.py 当前对本次condition整个entry赋值，再用setdefault补旧condition，导致同condition旧neighbors和keys[10]丢失。现归档U1 summary中新五档只有keys[5,20]，旧五档有neighbors及keys[10]。不能从缺失条目推断hash，更不能伪造历史已删除数组的hash。

- schema升级：记录每个数组自己的角色、condition、scene索引、shape/dtype、coverage、数据manifest hash、teacher checkpoint/array hash、L（数字槽）、offsets（邻居）、Farneback参数、flow_source、code commit、SHA256、完成标志。
- 按condition深层合并：只更新本次实际生成的neighbors或keys[L]，保留身份一致的其他条目；gops为各有效数字槽实际并集。不同模型/teacher/flow/offset/源manifest不能合并为同一缓存；不兼容则明确拒绝或另命名。增量keys-only绝不删除邻居记录。对同condition的旧来源字段不要用新的oracle flow_source覆盖全部数组。
- 写数组与summary使用临时文件、原子替换；reuse前检查元数据和hash、覆盖、shape，不允许仅exists即复用；smoke test/部分场景文件不混同全量。严格校验loader目标源身份。为正常、raw-flow、GT-flow诊断分别建立命名空间；不得在正常缓存原地--force覆盖为GT流。
- 当前U1历史缺失hash标为 unavailable；如果重建则提供新hash、重建源码、配置、输入和时间，明确这是重建证据，不声称恢复原始历史hash。重建后对历史L10固定模型逐帧输出回归，记录差异。
- 单元测试：先L10全量→keys-only L5/20→再次L10；断言邻居/L10 SHA不变；测试不兼容teacher、flow、offset、场景、缺失数组均拒绝。实际任务可使用2个场景做构建测试，但正式只评价指定27测试场景。

### 3.2 槽级身份
建立可导出的目标与8槽来源清单：condition、scene、target frame、L、每槽source frame、source kind（analog teacher、legal digital GT、padding/duplicate）、flow目标来源、warp数组身份、checkpoint hash、valid mask。源身份按实际loader逻辑，而非仅按理论偏移；边界clamp、邻居命中合法参考并被替换、尾部future无效必须显式标记。对所有L/条件机器验证：
- 非参考target prior与所有模拟派生槽均来自noisy的teacher-only；GT仅监督及合法数字源。
- 模拟估流不读取GT；oracle诊断单独隔离。
- 不允许把L5的数字参考缓存用于L10/20非参考身份。
- 以抽样独立前向、warp复算及全量身份检查为证据，不能凭输出像素相等证明无泄漏。

### 3.3 run_provenance
训练记录必须按实际args.cache_root/restored_root/warped_root解析，而非默认A1路径；记录实际已打开的summary及hash、条件集合、split、实际采样记录数、验证索引hash、raw/EMA、resume源和训练代码。G1/G2现有训练命令指向独立缓存，但旧provenance部分记录默认路径；追加纠正说明，引用当时实际存在的独立归档summary，不回填不可证明的历史证据。权重索引U1已补齐，验证其SHA与测试JSON一致并保留。

验收：cache_manifest_v2.json、slot_audit.csv.gz、provenance_reconciliation.json、自动测试日志。已删除历史缓存无法验证的部分标unknown；不能标全量历史验收通过。

## 4. P0-B1：U1十条件参考密度与完整视频

冻结已有U1 SFP raw 24k、PRAF EMA 52k，hash见 checkpoints_index.csv 与 metrics/u1_test_l10.json。统一用固定SFP meta L10。补齐旧五档L5/20，复核新五档L5/10/20（SFP修正后）；不重新训练。

| L | 数字比例 | 每条件非参考帧 | 十条件 | 完整视频每条件 |
|---:|---:|---:|---:|---:|
|5|20%|2160|21600|2700|
|10|10%|2430|24300|2700|
|20|5%|2565|25650|2700|

输出每L每条件Raw/匹配SFP/PRAF及仅参考hold-last、双向线性插值（尾部无未来用hold-last）逐帧、逐场景、逐条件和族均值；参考-only对照无需神经网络推理。完整视频：Raw/SFP所有100时刻真实模拟输入；Hybrid合法参考GT+PRAF非参考；Ideal Digital所有GT（PSNR∞，SSIM1）。完整视频Raw/SFP跨L应完全一致（同源、同固定SFP），Hybrid按L改变。完整集计入数字参考，非参考集不计。平均逐帧PSNR和pooled PSNR=-10log10(mean MSE)分别报告，不能对含∞的逐帧PSNR取普通均值后冒充pooled。每100帧未压缩数字载荷L5/10/20=1500/750/375 KiB，理想全数字7500 KiB；不是实际空口占用、功耗或交付率。

### 公共目标密度
定义C={测试scene×frame | frame mod 5 ≠0}，每档2160目标，十条件21600；明确使用原frame 0–99索引。三个L的dump按身份交集严格匹配C，不能只截断前2160帧。各L的Raw/SFP在C相同；PRAF输出分别统计。配对差L5−L10、L10−L20、L5−L20，按27场景联合bootstrap 5000次，seed20261213；同一场景重采样索引跨条件共享。报告各档及原/新族等权、联合CI、Q25/Q30及完整视频对照。Q25=PSNR≥25且SSIM≥.90；Q30=PSNR≥30且SSIM≥.95。

### 节省存储的实现
新增明确scene list/scene map的测试缓存模式（例如 --split test，待实现），按一档处理，27场景每档uint8六邻居约1.16 GiB、每L双数字槽约0.39 GiB，三个L+邻居约2.32 GiB/档（另计GT/先验/元数据）。先处理旧五档缺失L，再按需重建新族；全部统计可从已有dump可靠复用的部分不重算。先用L10对历史输出回归，不通过则停止检查。重建时保存真实scene到数组行映射；不要把scene243误作数组243或0。报告实际磁盘及时间开销，删除前归档summary、逐帧dump和重建命令。

## 5. P0-B2：90 dB补采敏感性（优先用现有dump）

源清单 audit/300KSPS_90dB_retransmission_sources.csv，共275源身份，train220/val29/test26。已有仅90 dB目标排除不是全任务。新增三种明确协议（对A1/U1及G1/G2已有L10，U1其他L完成后亦做）：

- T：现有90 dB目标排除，保留作为历史对照。
- C：由26个测试补采源身份构建集合B=(scene,frame)，在五档衰减**同步排除**所有目标身份属于B者，L合法目标掩码后计数。若分析十条件整体，可另对十条件同步排除并标明。
- W：按实际PRAF槽来源计算窗口，若target或实际使用的模拟邻居源属于B则排除目标；另输出更保守的W-all，含合法数字参考源（理想GT本身不受补采影响，所以仅为保守身份控制）。在所有比较档同步应用由同一源身份决定的mask。若源身份由数字槽替换，不能仍将其当模拟观测，报告尾部重复、边界和无效槽规则。

利用paired_multi_channel.py现有 --exclude-list 格式(condition_id,scene,frame)扩展生成共同mask，避免仅删除90 dB一档。输出每L每档排除数、实际目标数、受影响场景、主结果与T/C/W/W-all的Raw/SFP/PRAF均值和配对CI；按剩余目标算每场景均值，再场景等权；如某场景为空报告并统一处理。对非等帧数同时注明帧等权和场景等权。主训练保留补采样本，本实验只检验测试子集敏感性，不声称复原补采前失败尝试或测得丢帧率。

## 6. P1-A：90 dB真实模拟观测贡献（优先于更多专用模型）

科学问题：高噪声条件下，PRAF的收益究竟是否依赖真实当前模拟观测，而非仅靠两张理想数字参考和训练先验？现有PRAF−SFP和简单参考插值不足以隔离贡献。

优先使用U1同一权重、L10、0/80/90 dB、27测试场景，每档2430目标。固定同一数字参考身份和源GT，配对比较：
| ID | 目标模拟输入 | 六邻居模拟来源 | 数字参考 | 目的 |
|---|---|---|---|---|
| M0 | 正常 | 正常 | 正常 | 原模型基线 |
| M1 | 同场景参考-only代理帧 | 正常 | 正常 | 目标真实观测贡献诊断 |
| M2 | 正常 | 非数字槽用参考-only代理 | 正常 | 模拟邻居贡献诊断 |
| M3 | 所有模拟源用参考-only代理 | 同左 | 正常 | 固定权重无真实模拟输入诊断 |
| M4 | 正常 | 正常 | 正常 | 用与真实目标无关的扰动模拟源作压力诊断（可选） |

代理建议用当前L合法参考hold-last或双向线性插值；由同一参考调度得到全序列代理，绝不读取非参考GT。若采用跨场景或时间打乱的模拟源，固定seed、标明分布外，不作为主对照。M4若实施，应另明确被扰动的模拟槽及扰动类型，避免与M0同名混淆。
- 必须源级替换：同一源身份出现于目标、prior、邻居、派生flow的全部模拟路径都更新；M1/M2的目标/邻居角色定义若同一身份发生跨目标复用，按当前目标窗口规则明确实现。合法数字位置继续GT，不能因mask删除本应存在的数字参考。
- SFP prior与所有受影响warp重新计算；主对照使用代理数据生成flow，不能保留真实模拟输入估流泄漏；如另做固定clean/original-flow oracle，标注诊断。
- 输出实际源清单及断言：M3的前向图不存在来自真实模拟观测的输入或派生特征；meta中的速率、位置保持已知合法信息。固定权重M3属于分布外输入，差值仅说明该模型依赖真实模拟源，不证明最优参考-only方法性能。
- 可选但有价值：独立训练学习式参考-only基线（仅两数字参考、相对时间/位置；可用同PRAF骨干，构造代理和固定缺失mask，训练/验证均不读取非参考模拟信息；同场景划分、匹配更新预算，固定seed，测试三档共同目标）。这才是评估模拟链路相对学习式无模拟基线的更公平证据；若不做，明确限制。禁止使用GT目标估流或混入实际模拟图像。
- 每档报告均值、配对场景CI、达标率、典型高/低收益样例，重点比较90 dB；不预设必须正增益。无需为固定权重M0–M3重训。

## 7. P1-B：D2误差结构扩展、D3距离与估流

D2：沿用A1作历史机制对照，同时优先利用U1重建缓存时计算U1；先扩展到全部27测试场景×90非参考目标×五档。使用analyze_multi_channel_error_structure.py相同5×5 box低/高频残差定义、灰度分箱、横/纵lag1相关、行均值SD；明确零填充边界口径。连续非参考时间差仅计算同scene且frame+1的有效对（每场景80对），严禁跨场景和跨参考缺口；报告每条件2430目标及2160时间对。误差均值按场景聚合并联合bootstrap，报告Raw→SFP、SFP→PRAF变化及CI。暗部/亮部偏差注明0–31/224–255分箱；灰度缺失分箱不能用0填充。90 dB的纵向残差相关可能升高，不笼统说所有相关性均下降。若资源有限，先完成U1 0/80/90并标明范围，不假称A1全量完成。

D3：现有四场景每档684参考对（1–9帧距离各76）已足够生成描述性图。直接从alignment_a1.json提取by_distance曲线，画0/80/90及noisy/prior/GT估流，GT曲线跨档相同是同源GT的自然结果；不要声称完美流。若补全27场景，逐参考对保存scene/frame/prev-next/距离、对齐PSNR、FB mean与fraction；每距离有效513对、总4617对/档（尾部无未来参考不计）；按scene bootstrap，相关分析可先对每目标两个合法参考聚合后再算，或保留参考对级且明确聚类。固定模型GT-flow诊断仅为数字参考估流的受控替换；旧A1已有全测试5档平均+0.330 dB，90档+0.875 dB，无需重复。只有需要U1机制证据时才追加U1 0/80/90的GT目标Farneback诊断；单独命名缓存，禁止覆盖正常缓存。

## 8. 已完成新增P1的统计补验（无需重训）

G1/G2：从 g1/g2_test_l10.csv.gz 与 a1_test_l10.csv.gz 按source identity严格join，计算G1−A1(70)、G2−A1(90)的27场景paired CI（区别于各模型PRAF−SFP CI）；另报所有档均值与联合CI、Q25/SSIM变化。验证训练、验证与resume记录均排除留出条件；G1/G2的val子集200/200不同于A1 400/300，明确单seed、模型选择配方差异。不要仅因差异就重训；若未来要声称严格单变量，应统一验证索引与训练配方再复验。
D1：保留现有三专用SFP结果及配方差异，若已有逐帧dump则重算场景CI；若没有仅需SFP前向。不要用单点均值证明专用模型上限。暂不增加五套PRAF、FiLM/MoE或更多采集。

## 9. 交付与验收门槛

建议在 runs/attenuation_300ksps_20261213/revision_20261214/ 新建输出，旧文件不覆盖：
```
README.md                     # 实际命令、完成/部分/失败/延期、限制
audit/sfp_metadata_audit.json
audit/cache_manifest_v2.json
audit/slot_audit.csv.gz
audit/provenance_reconciliation.json
audit/regression.json
metrics/u1_per_frame_l{5,10,20}.csv.gz
metrics/u1_per_condition.csv
metrics/u1_full_video.csv
metrics/u1_common_targets.csv
metrics/u1_density_paired_ci.csv
metrics/retransmission_sensitivity.csv
metrics/heldout_vs_a1_paired_ci.csv
metrics/source_ablation.csv
metrics/error_structure.csv
metrics/alignment_by_distance.csv
figures/                      # PDF+PNG与数值源
configs/                      # 真实执行命令、权重hash、场景索引
```
命令与实际生成文件名可以调整，但需提供明确索引。大数组、权重不提交Git；逐帧压缩统计、必要hash/配置、脚本、可重建说明提交。先完成P0，再依据剩余算力完成P1，不因P1未完成而阻塞已修复P0的独立提交。最终报告标明所有未完成项，附原始数值与复算脚本。新U1结果经核查后才同步论文主仓库；既有R0结构消融、A1诊断和Xiph保留实际权重身份，不将所有旧结果重命名为U1。

**本轮默认不新增采集、不重训既有U1/A1/R0/G1/G2；核心是固定权重补测、可复算统计和真实来源审计。**
