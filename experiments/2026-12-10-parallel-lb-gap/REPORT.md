# 并行 LTR 的榜单落差

项目留存的 900 分子发布包已按 Kaggle 发布记录的 SHA-256 核验。用包里的代码和三个模型在冻结的 150 个有标签分子上重算，逐类 MRR@25 与发布前的记录一致。

榜单落差涉及两个同时改变的因素。参赛并行版沿用了训练适配器的参考库策略，又用只接收六路原始召回证据的 LTR 替换了完整 Baseline 的排名。18 个盲样本在两种切换中都发生首位变化。旧本地验证还显著低估了 Baseline 的早期排序，尤其是在模拟 Class 1 上。

| 模型 | 本地验证 MRR@25 | 用户报告的公开榜 MRR@25 | 本地相对 Baseline | 公开榜相对 Baseline |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.49092 | 0.526 | 0 | 0 |
| 并行 LTR | 0.64708 | 0.361 | +0.15615 | −0.165 |
| 并行 V3 | 0.65404 | 0.351 | +0.16312 | −0.175 |
| 并行 V4 | 0.64868 | 0.370 | +0.15776 | −0.156 |

比赛按官方结构 identity 计算第一处正确答案的倒数排名。公开榜用隐藏评测数据的公开分区。电脑上的 `test.parquet` 是演示文件，包含 400 个分子、1,213 条谱，字段里没有结构标签。对该文件的实验只比较候选覆盖、排名和运行链路。重放使用发布记录中的 900 分子权重，项目里另有一套 1,800 分子本地权重。 [官方指标](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/evaluation) · [比赛讨论中的文件说明](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741404)

## 发布版改变了哪些东西

发布包的冻结流水线停在 Cell 39。随后独立输出 Engine 1、Engine 2、PubChem 补充检索、P5、Analog 和 VT，再统一打分。原 Notebook 的后段 ICEBERG、GLACIER、共同候选融合、全局神经排序、APEX External Library、E180X、Formula、AN2、6P、STRAT 等环节没有进入这条路径。VT 本身仍使用其配置的神经打分。训练适配器在发布推理时也重建并屏蔽参考库，沿用了对打包外部谱库的隔离策略。

旧本地 Baseline 执行了 STRAT 等完整名单调整，但同样使用训练实验的参考屏蔽和外部库隔离。用同样谱组和参考库对照 Class 1 的 50 个 Query 时，从完整归档和发布版截断流程提取的六路候选 identity 及共同候选分数全部一致。两种特征表用发行的 LTR 重排均得到 0.88056。这将归档物料与特征读法的差异缩小到了已核验范围。 [六路归档核对](class1_archive_parity.csv)

Kaggle 保存 Notebook 版本时，如果发现 `test.parquet` 与公开演示文件哈希相同且未进入正式重跑，发行版会写示例提交作为占位。三版在发布记录里的可见输出 SHA-256 因此相同。这里的盲测强制走完整候选和模型打分路径，覆盖了常规版本保存略过的部分。

## 本地验证为什么偏乐观

- 三个验证类均从官方有标签的训练谱分组构造。按官方 identity 核对，150 个验证结构中有 115 个在实际用于 VT 的 FPNet fold0 发布训练侧结构表中，分三类为 41、38、36 个。所用表、折分和检查点均通过公开校验值检查。该核对的范围是训练侧结构成员，历史训练使用的具体谱仍未知。v80 的保存配置也指向同一份官方训练表。 [预训练重叠审计](pretraining_fold0_report.json)
- 屏蔽模拟 Class 2 的 50 个正确结构全部同时出现在 Engine 1 和 Engine 2 的已归档候选。这组结构在初始化时有 PubChem 或 COCONUT 结构成员证明。Class 3 即使屏蔽已知直查通道，目标仍来自公开训练结构。三个类别的本地逐类优势均为正，因此仅调整类别比例无法把本地优势变成公开榜上的劣势。 [分类型排名分解](validation_retrieval_vs_ranking.csv)
- 本地验证中位数每分子 8 条谱，20.0% 的分子有 1–3 条。公开示例中位数 3 条，62.75% 的分子有 1–3 条。公开示例全为 timsTOF，本地验证只有 20.6% 的谱来自 timsTOF。示例的比值只能说明这里的输入分布变化。 [谱数与仪器分布](spectrum_distribution.csv)
- 本地 Baseline 的 150 个首位候选全部留在并行并集内，正确结构的并集覆盖由 Baseline Top-25 的 93/150 变为 106/150。统一 LTR 多排对 30 个首位，也排丢 2 个首位。原始 Engine 1 分数占已发布统一 LTR 树分裂增益的 82.2%。删去这个特征、在相同 900 个分子上重训后，本地总体 MRR@25 仍约 0.6475。这个消融说明当前权重高度依赖 Engine 1 分数，同时表明本地数据里其它特征可以补偿它。 [树分裂增益](released_ltr_feature_importance.csv) · [同训练集消融](engine1_score_ablation.csv)

## 本地 Baseline 的逐阶段分数

同一 150 个有标签分子在 Baseline 的早期融合后已有 0.62130 MRR@25。Class 1 尤其受 E180X 影响。E180X 按公开结构来源标记并降权一部分候选。在这批从公开训练谱抽出的分子上，它把 16/50 个 Class 1 目标从首位降下，Class 1 的 MRR@25 从 0.87200 降到 0.56438。VT 接着将这批分子中的 11 个正确结构挤出 Top-25，最终 Class 1 Baseline 为 0.55369。并行 LTR 在同一类达到 0.88056，比 E180X 前高 0.00856，比最终 Baseline 高 0.32687。 [检查点指标](validation_baseline_checkpoints.csv)

| 本地 MRR@25 检查点 | 全部 150 个 | Class 1 | Class 2 | Class 3 |
| --- | ---: | ---: | ---: | ---: |
| Baseline 早期融合 | 0.62130 | 0.85056 | 0.98000 | 0.03333 |
| Baseline E180X 前 | 0.59669 | 0.87200 | 0.87807 | 0.04000 |
| Baseline E180X 后 | 0.50242 | 0.56438 | 0.88889 | 0.05400 |
| Baseline 最终 STRAT | 0.49092 | 0.55369 | 0.87039 | 0.04869 |
| 并行 LTR | 0.64708 | 0.88056 | 0.98000 | 0.08067 |

统一 LTR 比最终 Baseline 高 0.15615，比原链路早期融合高 0.02578。这些是同一批分子的真实阶段差异。

在本批 150 个分子上复用了原函数，完全重现存档中的 150 个 E180X 排序。随后固定进入 E180X 的候选，仅把其结构来源表换回完整公开训练表。Class 1 的正确首位从 25/50 降到 24/50，Class 2 从 41/50 降到 12/50，该类 MRR@25 从 0.88889 降到 0.28857。该对照只衡量 E180X 阶段。Class 2 的 Top-25 命中仍为 50/50，变动来自相同名单内部的排序。谱库屏蔽和结构来源先验的耦合显著影响本地比较，隐藏分区的同类表现没有标签可核对。 [本批来源表重放](validation_e180x_provenance.csv)

## 实际训练的分组不平衡

训练名单每类有 300 个分子，LambdaMART 要求一个分组同时含至少一个正候选和一个负候选。实际参与排序训练的 Class 1、2、3 分别只有 289、298、39 组。Class 3 验证有 7/50 的正确结构进入六路并集，V4 的正确结构可达范围也受这一步限制。本地 Router 在模拟类别上的正确数为 104/150，按类分别为 30、39、35。无 Router 的统一 LTR 在公开榜同样落后 0.165，三版共享的候选池与排序输入是优先核对的变量。

## 18 个公开示例分子的盲测

用固定种子选取 18 个分子并保留其全部 53 条谱。原 Notebook 使用本地挂载的比赛和原依赖，环境置为正式重跑，脚本校验原文件的 SHA-256。发行包也完成全部 18 个分子的特征提取，合计 3,483 个分子与候选组合，全部由六路并集产生候选。两条路径都检查了实际分子覆盖。 [原版运行凭据](test_original_report.json) · [并行运行凭据](test_parallel_report.json)

| 并行版本 | 首位与原版相同 | 原版首位在并集 | 原版首位留在 Top-25 | 并行首位等于 Engine 1 分数最高者 | 双方 Top-25 重合候选中位数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LTR | 0/18 | 16/18 | 8/18 | 18/18 | 8 |
| V3 | 0/18 | 16/18 | 8/18 | 18/18 | 7 |
| V4 | 0/18 | 16/18 | 10/18 | 18/18 | 10 |

原版各阶段快照显示，E180X 改变 13 个分子的阶段首位，VT 改变 8 个，Formula、AN2 和 6P 的组合再改变 2 个。同一分子可能在多阶段改变首位。原版最终首位中有 6 个到 VT 阶段才首次进入快照，这 6 个候选都在并行并集里。另有 2 个原版首位在早期融合阶段已经出现，但未进入并行并集。这一盲测说明同时存在候选路径差异和并集内排名差异。排名差异本身不提供正确性证据。 [候选对照](test_candidate_divergence_summary.csv) · [原版各阶段](test_original_stage_changes.csv)

### 固定参考库后的对照

再把同一批 18 个分子交给完整跑到 STRAT 的本地兼容版，使用并行发布版的同一份参考表和外部库隔离策略。两次运行的参考表 SHA-256 相同。原版和同参考库 Baseline 有 5/18 个首位相同，原版 15/18 个首位留在同参考库 Baseline 的 Top-25。Document Prior 报告的谱库命中分子数从原版的 18 变为同库版的 8。这里的命中是模块判断的谱库证据。 [同库运行凭据](test_matched_baseline_report.json) · [两条 Baseline 对照](test_original_vs_matched.json)

固定参考策略后，完整 Baseline 与三个并行版本各有 10/18 个首位相同。同库 Baseline 的 18 个首位全部在六路并集，但最终 Top-25 只保留其中的 13 个（LTR 和 V3）或 14 个（V4）。完整 Baseline 和截断流程导出的六路候选 identity 完全一致，逐通道分数在数值容差内一致。剩余首位差异出现在共享候选证据形成之后。 [同库排名对照](test_candidate_divergence_summary.csv) · [逐通道一致性](test_reference_channel_parity.csv)

| 三条路径的首位关系 | 每个并行版本的分子数 |
| --- | ---: |
| 原版与同库 Baseline 相同，并行版不同 | 5 |
| 同库 Baseline 与并行版相同，原版不同 | 10 |
| 原版、同库 Baseline、并行版三者都不同 | 3 |

同一批输入上，参考库和兼容策略可以改变最终预测，完整排序与 LTR 对同一参考库候选也会做出不同选择。公开演示文件的标签未知，因此这些归因针对管线行为。隐藏分区上各因素导致的具体 MRR 损失无法分开估计。 [首位关系明细](test_reference_and_rerank_disagreement.csv)

## Class 1 的三谱配对实验

从冻结验证集中固定抽取 18 个原有四条以上谱的 Class 1 分子。全谱条件有 431 条谱，三谱条件保留 54 条。参考库沿用原验证的校验值，未选中的 Query 谱仍从参考库排除。全谱条件从归档取候选，三谱条件从头检索，两个条件都用同一份发布代码和权重评分。三谱检索完成后才读取标签。 [运行凭据](thinning_report.json)

| 版本 | 全谱 MRR@25 | 三谱 MRR@25 | 差值 | 全谱 Top-1 命中 | 三谱 Top-1 命中 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LTR | 0.91889 | 0.86111 | −0.05778 | 16/18 | 14/18 |
| V3 | 0.91931 | 0.85185 | −0.06746 | 16/18 | 14/18 |
| V4 | 0.88205 | 0.81349 | −0.06855 | 15/18 | 13/18 |

正确结构的候选并集命中从 18/18 降到 17/18。该配对实测展示这批多谱 Class 1 分子对谱数的敏感程度。样本仅覆盖一个模拟条件，隐藏集的谱数、仪器分布和分数影响仍未知。 [结果表](thinning_summary.csv)

## 本地复现

在完整的 CASMI 本地环境中，从项目根目录依次运行。此处提供实验脚本与统计汇总。运行还需要原始 Notebook、项目模块、比赛输入、模型和历史运行归档。四个 `parallel_lb_probe.py` 阶段共享同一实验配置，逐个运行可以避免并发加载大型索引。原版使用独立 WSL 挂载空间运行，绘图库 `seaborn` 由本次隔离的 `.plot-deps` 提供，比赛文件位置在挂载视图中保持原始大小写。 [推理诊断脚本](../../parallel_lb_probe.py) · [分析脚本](../../analyze_parallel_lb_gap.py)

```bash
source ~/.venvs/casmi-ltr/bin/activate
python parallel_lb_probe.py parallel
python parallel_lb_probe.py original
python parallel_lb_probe.py thin
python parallel_lb_probe.py matched
python analyze_parallel_lb_gap.py test
python analyze_parallel_lb_gap.py validation
python analyze_parallel_lb_gap.py profile
python analyze_parallel_lb_gap.py e180x
python analyze_parallel_lb_gap.py pretraining
python analyze_parallel_lb_gap.py ablation
```
