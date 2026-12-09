# 2026-12-09 CASMI 分层实验

训练使用 1,500 个分子，每类 500 个。验证使用另行抽取的 300 个分子，每类 100 个。训练、验证和三个类别之间以官方结构 identity 查重。候选全集冻结在 STRAT 输出，Baseline、V2、V3 和 V4 在同一候选集合上比较。V4 使用软路由。

## Kaggle

| Notebook | 追加 Input 包含的文件 |
| --- | --- |
| [06_ltr_v2_class123.ipynb](notebooks/06_ltr_v2_class123.ipynb) | `ltr_v2.txt`、`feature_schema.json` |
| [07_ltr_v3_class123.ipynb](notebooks/07_ltr_v3_class123.ipynb) | `ltr_v3.txt`、`feature_schema_v3.json`、`class_router.txt`、`router_schema.json` |

两个版本均沿用原比赛 Input、23 个固定版本 Dataset 和 `popwenman/casmi26-scorer-train-v80/1`。启用 Tesla T4 GPU，关闭 Internet。每版追加对应的私有权重 Notebook 输出。权重输出只包含模型和 schema，供比赛 Notebook 读取。

先核对可见运行的 `ltr_inference_report.json`。两个版本的 `submission_before_ltr_sha256` 应一致，`scored_queries` 应为正，报告中的 `submission_sha256` 应与该版本的 `submission.csv` 一致。正式提交走 Kaggle 的评测队列。可见运行只检查可见样本与提交文件。

## 本地复跑

在已完成环境安装、Inputs 下载和历史产物保留的 WSL2 项目目录中运行。原始 1,000 个分子的特征表及审核结果、保留的 300 个 Class 1 特征以及旧验证 ID 是本轮固定的历史输入。令 `--inputs` 指向已验证的原始 Inputs 目录。

```bash
source ~/.venvs/casmi-ltr/bin/activate
python class123_selection.py select
python class123_selection.py screen3
python class123_pipeline.py extract train1
python class123_pipeline.py extract train3
python class123_pipeline.py assemble
python class123_pipeline.py train
for panel in validation1 validation2 validation3; do
  python class123_pipeline.py extract "$panel" || exit
done
python class123_evaluate.py
python class123_records.py
```

## 结果文件

| 文件 | 内容 |
| --- | --- |
| `validation/module_recall_by_class.csv` | 各类别、各检索或打分来源的总命中和 Recall@25 |
| `validation/module_ranking_by_class.csv` | 各排序阶段的 Top-1、MRR@25、相对上一可用阶段的新增和丢失命中 |
| `validation/models_by_class.csv` | 各类别的 Baseline、V2、V3、V4 指标 |
| `validation/models_overall.csv` | 300 个分子的总体指标 |
| `validation/router_by_class.csv` | 各类别 Router 正确数及正确率 |
| `validation/router_evidence_check.json` | 同一 Router 使用提交版证据和本地 Engine 2 诊断证据的对照 |

各类指标的分母为 100。CSV 同时记录实际有输出的 Query 数量。未运行或没有可用证据的模块标为 `unavailable_or_inactive`。本地留存的 `validation/report.json` 还包含 Router 混淆矩阵、各批回退及推理耗时。训练表、候选结构、标签与逐分子结果保留在本地。

Class 1 的新增场景固定使用一条 Query 谱。Class 2 和 Class 3 使用每个分子的全部观测谱。谱条数可影响 Router 结果。原有预训练模型可能见过部分验证分子，本轮指标用于比较本地检索模拟条件下的排序表现。

提交版与训练共用特征提取代码。提交版的原始 Pipeline 输出没有 Engine 2 候选级谱库分数、FPNet 分数及质量窗口计数，派生的三个 Query 特征按缺失值规则处理。只恢复这两份本地 Engine 2 诊断文件后，同一个 Router 在 Class 1 的识别从 14/100 变为 98/100。各模型主表使用提交版可读取的证据。
