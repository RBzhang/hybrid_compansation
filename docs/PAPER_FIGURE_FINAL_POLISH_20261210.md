# 第三轮：统一论文图表与最后的统计修正（feat/analog-v3）

> 2026-12-11 新增系统级对照：[SYSTEM_BASELINE_COMPARISON_20261211.md](SYSTEM_BASELINE_COMPARISON_20261211.md)。仅现有真实模拟数据和GT理想数字上界，不重训、不新采集，只向本分支交付。

2026-12-10；基线 ea69550342540bef18e33b92dfe532ae7f976ba7。先阅读同目录 [全稿绘图规范](PAPER_FIGURE_PRESENTATION_STANDARD.md)。本轮不扩大研究范围，以最后整理为目标；不重训、不换权重、不覆盖旧实验、不纳入wireless。仅在本分支工作，所有交付只提交并push origin feat/analog-v3；不访问、不修改、不通知论文主仓库，不跨分支合并。新产物 runs/paper_figures_final_20261210/，原两轮目录保留。P0为论文图表及统计，P1为可选计时补测，不阻塞P0。

## P0：图表清单

| 任务 | 数据/脚本来源 | 最终绘图 |
|---|---|---|
| F-A1 | A1R/summary.json、a1r_analyze.py、原逐槽结果 | (a) 像素速率→对齐参考PSNR，区分数字/模拟参考；(b) 实际参考距离→对齐PSNR，Raw/SFP/GT oracle；(c) 估流替换范围分类横轴→恢复PSNR增益及纵向场景CI |
| F-A2 | 第一轮A2/data.csv、A2R/data.csv、a2r_quality.py | 五档共同横轴：绝对PSNR、SSIM、相对匹配SFP增益及场景CI；联合Q25/Q30另面板或独立紧凑图；已有ECDF和真实定性图保留 |
| F-A3 | A3R/audit.json、a3r_audit.py | REDS五档+均值对参考比例5/10/20%；Xiph训练×测试矩阵；固定L20逐序列共同目标差值散点/箱线（按测试比例分类） |
| F-A4 | 第一轮A4、A4R/data_absolute.csv | 六类退化2×3/3×2，共享图例；各退化强度为独立数值横轴，PSNR loss为纵轴，PRAF与DA、L5与L10区分 |
| F-A5 | A5R/data.csv、a5r_motion.py | 运动代理横轴、同帧收益纵轴散点；低中高分组横轴、收益纵轴；L10训练模型测试L5/L10明确标注 |
| F-A6 | A6R/summary.json、a6r_analyze.py | (a) 像素速率→PSNR（SFP、正常PRAF、independent-off、all-digital-off），(b) 替换范围→相对正常PRAF的差值与场景CI；旧raw-flow单独标记 |
| F-A8 | A8R/summary.json、a8r_analyze.py | 像素速率→绝对PSNR/损失；30/20dB噪声与30%块丢失按类别或独立面板展示，不把不同物理量连线；另图展示deg-flow−clean-flow配对差及CI |
| F-A7 | A7R/profile.json及可选修复测量 | 参数量分类图；仅可信模块前向时间，若真正在线复测通过再加入；不同模型不沿宽度连续轴混入集成 |

F-A1的1.91 dB对应全部八槽，0.731对应所有数字派生槽，0.444仅独立数字槽；GT估流+0.165为oracle诊断，不写SFP达到oracle 80%。优先从既有数据重绘；原没有未对齐基线的第二轮summary不要从不同来源强行拼入未对齐曲线。保留真实图像样本与ROI，不重新选样。Gated-Fusion 28.5721与28.151来自不同配置，标注L10训练/L5测试及邻居配置，不能替换混用；只有聚合值的模型不画虚构CI。

## P0：最后统计与证据修正（原则上CPU）

1. A2-R：从已存逐帧CSV重新核对联合门槛，README中的纯PSNR≥25一列与JSON不一致（PRAF约97.0%，不是71.4%；Raw/SFP也非报告中的零）。逐档精确复算并更新新总表，所有模型同帧。保持PRAF Q25=71.36%、Q30=24.85%，相对24k SFP +6.3335 dB [5.789,6.924]、相对Raw +9.5829 dB [9.023,10.152]；实际值和精度以数据为准。第一轮A2已采用场景cluster bootstrap，不要误称其为逐帧CI。补充所有指标定义与原始来源。
2. A3-R：实际读取文件fold必须等于scene_fold[scene]，对每个cell/fold/rate进行断言；先检测重复再建dict。每格共同集合69165、每档13833、32序列且六格哈希相同应复现。修正 matrix_own_set（现有代码先过滤frame%5再计算，实际为共同集）：保留过滤前的各自原集合、真实fold×rate计数与三种等权定义，再分别计算；否则字段改名为 filtered_set，不冒充原集合。补充REDS各L缓存来源、真实索引审计，未测三格保留空白。Xiph公共矩阵优先报告折等权，同时注明该实现为每折帧等权后八折等权；若比较旧fold×rate口径则明确核对。不要混用序列/折/帧权重。
3. A5-R：a5r_motion.py 的 frame_equal 与 sequence_equal 当前均为32序列平均，fold_equal为折内序列平均，非要求的逐帧/每折逐帧口径。改为 frame_equal=所有匹配帧差值均值；sequence_equal=32序列均值等权；fold_equal=每折所有匹配帧差值均值再对8折等权；如果增加fold×rate等权另命名。load_dump检测原始重复、跨折重复及实际fold归属，断言L10 77805、L5 69165匹配记录；各序列帧数和各折均值提交CSV。序列等权L10 3.7787、L5 4.3191及Spearman −0.7248/−0.6764保持作为交叉核对。L20先验不再要求补推理，标为deferred即可。L5/L10各自目标集合的收益不能当作间隔配对差；如有共同集合比较则单列。
4. A6-R：已有固定权重数字派生槽替换结果（30.653→25.0126，损失5.6404 dB）保留；归档build_teacher_test.py实际命令、checkpoint SHA256、输入noisy/cache哈希、teacher-only生成日志与抽样重算审计（尤其数字参考时刻）、逐场景配对差与目标ID哈希；不要仅凭像素不等于GT证明无泄漏。修正slot_counts的分母：独立槽21600/86400，全部数字派生槽37800/86400，全部槽86400/86400；另可列所选槽内覆盖率。旧raw-flow对照与all-digital-off的差值仅说明该固定配置的变化；不宣称纯模拟最优上限。无新的证据要求重推理，缺证据则明确标注。
5. A8-R：从两变体已有逐帧dump按(rate,scene,frame)配对，核对相同源退化、相同目标；对 deg_flow−clean_flow 直接计算每档和五档等权场景cluster bootstrap 5000次、seed=20261210，按27个共同场景联合重采样；输出逐场景差、均值、95%CI和胜率，不得由各自相对normal的CI相减。原差值噪声30dB −0.0056、20dB +0.0002、块丢失 −0.9444 dB；如区间跨零仅说未观察到明确差异，不宣称等效或所有噪声免疫。保存 source_audit.json、种子/源身份与复用证据（每档540源、重复引用次数）、权重/目标哈希。若本地dump在则只统计，无需重推理；缺失如实记录。A1/A6/A8所有场景CI最好提交每场景聚合及运行命令以便独立复算。

## P1：修复 A7-R 在线计时（可独立延期）

现有 a7r_profile.py 的 online 循环实际只有6个邻居，输入已预对齐，产生的refs未传给PRAF；所谓cache读取发生在计时外。73–75 ms不是在线流水线实测。若没有时间直接排除该数字，保留参数量1,678,625和6,586,625及可信模块微基准，不把47–48 ms称为完整cache流水线。

如补测，必须加载实际SFP和PRAF EMA并传入实际meta，读取真实未对齐源（六邻居+两个独立参考，命中数字时刻用原数字源；实际可复用warp须记录次数）。在线用当前SFP输出按原缓存相同量化/warp规则估流，真实新warp张量输入融合，绝不回退到旧预对齐张量；缓存模式单独读缓存，计时从真实dataset读取开始，不预先构建batches后称cache读取。GPU同步，固定样本（100/300/500 kSPS，各至少100目标，覆盖多场景），预热完整路径≥20帧，建议3轮；每帧实际total wall-clock及阶段、p50/p95/p99、显存、CPU/GPU线程与功耗状态/监测、cache模式、排除网络和未来参考等待。在线与缓存同帧质量比对，记录像素差、PSNR/SSIM和实际调用数，检查新对齐结果确实参与融合。若不一致先解释数值/数据来源差异，不直接宣称实时。无新增训练、无额外新模型。

## 交付

提交统一图例/坐标规范脚本、最终图CSV/PDF/PNG、figure_index.csv、每项audit/summary/manifest、README汇总pass/partial/deferred/failed。图的输入数据及CI统计可独立追溯；大dump本地保留，轻量逐场景表和哈希入Git。先确认当前分支和git status，保留已有工作，正常commit并仅push origin feat/analog-v3。无任何跨仓库通知、同步或访问要求。
