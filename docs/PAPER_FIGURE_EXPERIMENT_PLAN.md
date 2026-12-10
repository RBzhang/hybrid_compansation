# 论文图表补充任务：七档受控衰减恢复

> 第二轮修正与交付要求见 [PAPER_FIGURE_EXPERIMENT_REVISION_20261210.md](PAPER_FIGURE_EXPERIMENT_REVISION_20261210.md)，冲突时以新要求为准。本地工程仅负责本分支的提交，不承担跨仓库动作。

日期：2026-12-10。基线 b56d58c；论文 [Hybrid_video @ 6dfceb4](https://github.com/RBzhang/Hybrid_video/tree/6dfceb454c612340c1e4b984ccc0b23837e8266a/paper)。仅针对main的320×180补充批次，沿用原八条件混合训练的最终无FiLM PRAF-S权重 runs/window_v3_mixed_distill_nofilm_heavy_275k/best.pt 和原专用模型、匹配先验；不重训、不改condition ID/归一化（原映射保留）、不展示wireless。五档320×240和Xiph任务在feat/analog-v3另行安排。

| ID | 优先级 | 任务 | 类型 |
|---|---|---|---|
| W1 | P0 | 七档PSNR、配对增益、Q25联合图 | 现有数据聚合 |
| W2 | P0 | 中等衰减定性样本 | 已有权重推理 |
| W3 | P1 | 场景级配对CI与收益分布 | dump分析，缺失才推理 |
| W4 | P1 | 七档参考错配与质量失败 | 现有诊断聚合 |
| W5 | P2 | 在线估流和缓存阶段耗时 | 固定权重profiling |

## W1：三子图，无需重跑

仅筛选0dB,-10dB,-20dB,-40dB,-50dB,-60dB,-70dB；每档2430模拟测试帧，合计17010。以主仓库七档CSV交叉校验，原专用模型与最终共享模型评估JSON、runs/paired_final_single_vs_nafnet为来源。输出(a) Raw/SFP/Specialist/PRAF-S绝对PSNR，(b) PRAF-S相对SFP配对增益及95%帧级bootstrap区间，(c) SFP/Specialist/PRAF-S的Q25。横轴使用实际衰减值或明确类别标签（不补-30）。七档均值专用31.432、PRAF-S31.352、配对增益1.736 dB、SSIM .921、Q25 77.8%；重新聚合须一致。不平均各档CI端点作为总体CI，不复用原八档平均。保留旧数据归档。

## W2：补充-50 dB中位样本

复用 make_final_figures.py（--condition --cache --restored-cache --warped-cache --checkpoint --samples --baseline --out-dir），按配对收益选median/high/low。优先-50 dB中位，-40 dB备选，先固定规则再查看图。使用原匹配NAFNet dump和最终无FiLM共享dump，核查checkpoint归属。如缺共享dump，evaluate_window.py --arch v3 --neighbor-source restored --samples-out ... --out ...，原完整帧、邻居、metadata与缓存；不传 --film、不重映射条件ID，路径按原配置。Raw/SFP/PRAF-S/GT同ROI放大、PSNR/SSIM、scene/frame、真实条件、配对收益与选择分位，保存manifest。保留0 dB中位及-60 dB高/低收益原样本，与新图组成四组，不挑最佳样本，不展示wireless。

## W3：场景级置信区间与收益分布

以(condition,sequence_id,frame)精确连接已有dump，每档27场景、2430帧，审计重复/缺失。run_final_paired.ps1历史列表含wireless且主要指向专用权重，不能直接当共享七档脚本；建立白名单与最终共享真实dump入口。按场景cluster bootstrap 5000次，固定seed；每档配对均值差、场景级CI、逐场景增益、逐帧胜率及PSNR/SSIM ECDF。若汇总七档，以共同场景ID联合重采样并说明等权规则，不能把七档帧全部当独立观测。与原帧级CI并列，不混称。仅在dump缺失时重推理。

## W4：参考失配

读取 runs/diagnostics/v3_robustness_final_nofilm_{0dB,neg10,neg20,neg40,neg50,neg60,neg70}.json。图(a) 各模式相对自身诊断clean PSNR损失（至少key-spatial-shift、sequence-wrong），(b) Q25 clean与错配对照。现有七档平移损失0.087–0.222 dB，整组错配1.048–1.887 dB，-60 dB Q25 53.3→10.0%。诊断clean和正式表存在微差，不可混用。可附occlusion_0dB/neg60流一致性分层，保持非因果限定。专用模型仅报告已核验0/-40/-60的独立对照，未全量核验不声称七档范围。不需重跑。

## W5：可选耗时

复用 evaluate_window.py --online-align 和 runs/diagnostics/online_0dB.json、online_neg60.json。在相同设备、batch=1、精度下预热并同步，测光流、SFP、融合、总计算耗时p50/p95、显存、缓存体积，优先0/-60。聚合PSNR一致不等于逐像素位一致，更不是无线实时交付。跨分支不同设备分别报告。非本轮阻塞。

## 交付

新建 runs/paper_figures_wired7_20261210/，每任务保存data.csv、summary.json、矢量PDF、PNG、manifest.json及命令。manifest包含固定commit、checkpoint SHA256、原condition映射、split、目标帧身份哈希、缓存、seed、ROI、统计类型、运行环境。Git提交轻量结果和脚本，原始八条件不覆盖。优先W1/W4（无需GPU），其次W2/W3，最后W5。缺权重或缓存则记录阻塞，不伪造结果。完成后只将结果、脚本及验收记录提交并推送至本实验分支，不需要访问、同步或通知其他仓库。本文档仅计划，尚未执行。
