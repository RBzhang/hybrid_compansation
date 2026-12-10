# 论文图表补充实验计划：五档 REDS / Xiph（固定权重）

> 第二轮修正与交付要求见 [PAPER_FIGURE_EXPERIMENT_REVISION_20261210.md](PAPER_FIGURE_EXPERIMENT_REVISION_20261210.md)，冲突时以新要求为准。本地工程仅负责本分支的提交，不承担跨仓库动作。

日期：2026-12-10。基线 d4b6839；论文 [Hybrid_video @ 6dfceb4](https://github.com/RBzhang/Hybrid_video/tree/6dfceb454c612340c1e4b984ccc0b23837e8266a/paper)。仅使用已有权重和采集数据；不重训，不展示旧 wireless 条件，不覆盖原始结果。PRAF 为 BurstK6 base64/52k EMA；PRAF-DA 为退化感知版本；保留内部 key/gop 标识以便复现。

| ID | 优先级 | 任务 | 类型 |
|---|---|---|---|
| A1 | P0 | 原始目标与SFP估流严格对照 | CPU光流+固定权重推理 |
| A2 | P0 | 五档主实验配对增益、质量分布、定性图 | dump分析/补推理 |
| A3 | P0 | 参考间隔公共目标帧对照 | dump分析/补推理 |
| A4 | P0 | 六类参考退化组合图 | 已有JSON重绘 |
| A5 | P1 | Xiph逐序列分布与运动分层 | 数据分析 |
| A6 | P1 | 所有数字参考派生槽的替换消融 | 固定权重推理 |
| A7 | P1 | 参数量、显存及阶段耗时 | profiling |
| A8 | P2 | 所有参考派生槽统一退化 | 固定权重推理 |

## A1：恢复先验引导估流的直接证据

原 wireless 24.69→26.54 dB 诊断已撤出论文。docs/ANALOG_ADAPTATION.md 的 d=2/3/5 对齐结果只证明预对齐的作用，不证明SFP估流优于原始估流。
- 固定 L=10、五档320×240 REDS测试集，每档2430个模拟目标，保持相同参考索引、源参考图、目标帧和有效标志。先小规模冒烟，再完整27场景。不要用测试结果调参。
- 复用 build_analog_warped_cache.py 的 Farneback/remap（flow-scale=0.5，其余参数一致），建立独立缓存和入口。比较未对齐、raw target估流、SFP target估流；可选GT target估流作为不可部署oracle。当前缓存默认restored target估流；eval_analog_flow.py learned vs Farneback 不能替代本对照。
- 对齐参考与同一GT计算PSNR/SSIM，整图和有效区域分开，边界规则一致。逐参考记录 rate,scene,frame,ref_frame,distance,prev_next,mode,psnr,ssim,valid_fraction；尾部重复填充标识，不把不存在的未来参考当真实参考。按距离/速率聚合，场景级配对bootstrap。
- 固定同一PRAF权重替换对齐缓存，仅改变估流目标，先数字参考槽、再全部参考槽，其他先验、参考源、邻居和标志不变。报告最终PSNR/SSIM/Q25和配对胜率；不预设SFP一定有益。
- 图：(a) 五档未对齐/raw-flow/SFP-flow参考PSNR，(b) d=1…9对齐质量与差值，(c) 最终PRAF相对raw-flow的增益与场景级CI。与接收仓库RX2简单融合失败图互补。

## A2：主实验完整图与定性样本

固定L=5，使用 runs/analog_burstk6_base64_48k_ssim_v1 的原EMA加载方式（核对 run_key_deg_eval.ps1 和原 cross_gop5 评估）。对照同帧Raw、12k单帧、24k增强SFP、Gated-Fusion、PRAF；集成另列。优先利用逐帧JSONL；不足则 evaluate_analog.py --samples-out --out 重评估。PRAF参数 --dataset analog --gop 5 --split test --rates 100,200,300,400,500 --arch burstk --base 64 --neighbors=-3,-2,-1,1,2,3；其他模型使用各自原配置，checkpoint及缓存路径核对原运行脚本。逐(rate,scene,frame)连接，每档2160目标，共10800；核对重复、缺失、场景划分和尾部。输出PSNR、SSIM、Q25/Q30、相对raw及匹配SFP增益、逐帧胜率、27场景cluster bootstrap 5000次固定seed。原6.57 dB是12k单帧对照差，24k匹配收益需独立核对。

定性图：每档按预定义中位收益选样，另外选高运动或低收益例；跨速率同场景帧取交集。Raw/SFP/PRAF/GT同一ROI、尺度和真实数值；记录scene/frame/rate、权重及选择规则。可选统一色标误差图。不要仅挑最佳图片。

## A3：严格公共目标帧间隔对照

原L5/10/20评价集合不同。对同序列取 A5∩A10∩A20，A_L={t:t mod L !=0}，核对0-based索引和序列尾部。REDS每档预期2160共同目标，Xiph按实际长度及fold清单计算。各间隔仍按真实参考索引构建缓存，固定权重/先验/目标身份。REDS base48三档已有；base64仅L5/10，新增L20固定权重推理可选，缺缓存则记录未测，不补数。Xiph用各折原L20训练权重测试L20/10/5，不跨折混用。优先inner join已有dump，缺失用 evaluate_analog.py --dataset xiph --fold ... --gop ... --samples-out ...，原参数参考 run_xiph_fold_gop20.ps1。输出原各自集合与公共集合两种口径；画(a) REDS参考比例对PSNR/SSIM，(b) Xiph训练/测试矩阵（未测格保留空缺），(c) 逐序列公共帧配对增益散点/箱线。折间SD不是CI，序列等权和帧等权分列，同源内容族未隔离。

## A4：六类退化（无需重跑）

读取 runs/key_robustness_gop5_compare.json、runs/key_robustness_gop10_compare.json 及对应base/deg JSON；核对每档400帧、固定seed、同样本同扰动。损失=各模型自身clean PSNR减扰动PSNR；同条件DA−base另列。新增shift1px/shift2px、rot0.5deg/rot1.0deg，与noise、quantization、block loss、occlusion共六面板。共享图例，颜色区分模型、线型区分L。几何错位可能为负收益，照实绘图。独立预对齐参考槽扰动不代表所有参考派生邻居均受损。

## A5：跨来源分布与失败场景

复用 runs/xiph_cv_density_summary.json、runs/xiph_cv_density_paired.json、runs/xiph_cv_paired.json 及 analyze_xiph_density.py/analyze_xiph_cv.py。核查32序列（fold0已补齐），绘制逐序列L20→L10/L5均值差和L10匹配先验增益，标注football/bus/news等。可按GT相邻帧差或固定光流指标对所有序列运动分层，不只挑好坏案例；相关不等于因果。A3完成后增加公共目标帧版本。无需重训。

## A6：严格无数字参考的固定权重消融

evaluate_analog.py --ref-mode keys-off 只替换独立槽；analog_data.py 中命中参考索引的邻居仍可能含GT。新增显式模式，追踪所有输入槽来源，替换所有GT派生槽为同时间真实模拟观测或SFP（先核查该时刻有真实采集）；若缺失，明确mask/重复当前观测。重新构建对齐和有效标志，不在已经GT对齐的缓存中只换像素。normal / independent-slot-off / all-digital-derived-off 同一目标、权重、形状。至少L5五档，L10可选。保存输入槽审计；这是固定权重分布外消融，不是重新训练的最优纯模拟基线。

## A7：模型复杂度与耗时

实际实例统计SFP/融合参数、融合前向次数；相同设备、分辨率、batch=1、精度下预热并同步，记录SFP、光流、融合、端到端计算耗时p50/p95、峰值显存、缓存命中与CPU/GPU传输。区分在线与离线，集成是四次融合而非宽度连续变量。图为参数/时延—PSNR散点，缺测则仅做分类PSNR图。不把计算耗时当无线交付时延，保留训练预算和增强差异。

## A8：统一参考派生槽退化（可选）

在源参考上加统一扰动后重新对齐，所有同源参考派生槽共享扰动。优先30/20 dB噪声和30%块丢失，固定seed，与A4独立槽诊断区分；不声称是真实数字误码。

## 交付

新建 runs/paper_figures_20261210/ 各任务目录，导出 data.csv、summary.json、figures/*.pdf/*.png、manifest.json、README.md。记录commit、checkpoint SHA256、EMA/raw、split/fold、场景名单、rate/L、目标ID哈希、缓存版本、seed、命令及软硬件；逐点数据含单位、样本数和CI类型。大文件本地保留，Git提交轻量结果及脚本。不覆盖旧实验，不因不利结果删样本。优先A4→A1→A2→A3→A5→A6→A7→A8。验收先核对30.65/29.34 dB和Xiph原矩阵；若无法复现记录差异。完成后只将结果、脚本及验收记录提交并推送至本实验分支，不需要访问、同步或通知其他仓库。本文件仅计划，尚未运行新实验。
