# 论文分析数据汇总

依据 [rethinking.md](rethinking.md) 的 RQ1–RQ3 和 [section3.md](section3.md) 的实际实验范围整理。正文取数入口是 [第 3 节最终数据清单](FINAL_DATA_INVENTORY.md)，其中列出表 3-1 至表 3-7 和附图对应的文件。复制文件保留仓库相对路径和原始字节。`SHA256SUMS` 可用于逐文件校验。

## 按论文用途查找

| 论文用途 | 数据入口 |
| --- | --- |
| §3.1／任务、候选、数据划分与训练设置 | [SLJA 划分](runs/section3-archive/runs/slja-v1/data/) · [LexEval 划分](runs/section3-archive/runs/lexeval-v1/data/) · [正式划分及类别计数](qwen35_sft_experiment_summary/tables/dataset_splits.csv) · [SLJA 数据包元数据](data/SLJA/) · [LexEval 数据包元数据](data/LexEval/) · [模型与训练配置](configs/) · [训练预算](qwen35_section3_supplement_summary/tables/training_budgets.csv) |
| RQ1／§3.2–3.3，早期答案状态及全过程 CCR | [第 3 节主表](qwen35_section3_supplement_summary/tables/section3_main_metrics.csv) · [检查点逐题测量](runs/section3-supplement/measurement_questions.jsonl) · [逐题补测缓存](runs/section3-supplement/measurements/) · [原始生成及 CCR 曲线](runs/section3-archive/runs/) · [进度曲线](qwen35_section3_supplement_summary/tables/section3_gold_curve.csv) · [槽位方向](qwen35_section3_supplement_summary/tables/section3_slot_direction.csv) · [终点 KL 对照](qwen35_section3_supplement_summary/tables/section3_endpoint_ccr_comparison.csv) · [阻断核验](qwen35_section3_supplement_summary/tables/isolation_checks.csv) |
| RQ2／§3.4，局部判断翻转及 C/E/Q | [最终重打分表](qwen35_section3_supplement_summary/tables/section3_ceq_final_rescored.csv) · [最终同题表](qwen35_section3_supplement_summary/tables/section3_ceq_final_paired.csv) · [C/E/Q 校准、读出与复核缓存](runs/section3-supplement/ceq-runs/) · [冻结运行清单](runs/section3-supplement/manifest.json) · [历史干预输入与逐题结果](runs/qwen-ceq/) |
| RQ1–RQ3／§3.5，四象限及同题迁移 | [基座开发集阈值](qwen35_sft_experiment_summary/tables/base_ccr_thresholds.csv) · [基座与当前象限分组](qwen35_section3_supplement_summary/tables/metrics.csv) · [迁移矩阵](qwen35_section3_supplement_summary/tables/quadrant_migrations.csv) · [逐题迁移](runs/section3-supplement/migration_questions.jsonl) |
| RQ3／§3.6，后训练检查点、准确率分解和方法对照 | [最终主表](qwen35_section3_supplement_summary/tables/section3_main_metrics.csv) · [准确率分解](qwen35_section3_supplement_summary/tables/section3_accuracy_decomposition.csv) · [配对统计与区间](qwen35_section3_supplement_summary/tables/paired_statistics.csv) · [三方法共同有效题](qwen35_section3_supplement_summary/tables/common_cohort.csv) · [DPO 双口径与异常诊断](qwen35_section3_supplement_summary/DPO_DIAGNOSIS.md) |
| 历史汇总、训练过程与探针 | [基座](qwen35_base_experiment_summary/) · [SFT](qwen35_sft_experiment_summary/) · [DPO](qwen35_dpo_experiment_summary/) · [GRPO](qwen35_grpo_experiment_summary/) · [三方法探针对照](qwen35_grpo_experiment_summary/tables/sft_dpo_grpo_probe_comparison.csv) · [实验覆盖说明](reports/qwen35_experiment_coverage.md) |

第 3 节最终表覆盖 SLJA、LexEval，Qwen3.5-4B、9B，以及基座和 SFT、DPO、GRPO 的 25%、50%、100% 检查点，共 40 组、32,000 条逐题检查点记录。局部编辑保留 1,029 条有效重打分和 33 个有效同题配对。冻结 C/E/Q 运行由 `manifest.json` 的 `ceq_output` 指定，`readouts/legacy/`、`readouts/dev/`、`readouts/locked/` 分别保存历史重打分、开发校准和锁定集读出。历史 ECI 辅助字段（EarlyRank、Top1Margin、P0_final、并列标记）及训练步级记录位于各方法的 `details/`。

正式实验的 8 份 train、dev、probe、test JSONL 位于 `runs/section3-archive/runs/{slja,lexeval}-v1/data/`，以历史实验 `sources.csv` 的 SHA-256 为准。`data/SLJA/` 和 `data/LexEval/` 中的清单及报告对应原始数据包版本。正文对齐训练题数取第 3 节训练预算表。训练检查点目录收录预算、检查点和评分模板元数据。原始 LoRA 权重与 tokenizer 词表属于模型资产。

## 本地缺项与计划项

| 文档中的需求 | 当前本地状态 |
| --- | --- |
| 决定性法律条件配对、输入层无关扰动 | §3.4.1 已列为后续研究。本地保留 §3.4.2 的局部判断编辑数据。 |
| PRIME、匹配的 outcome-only RL 对照、额外随机种子与跨架构复验 | 研究计划中列出的扩展或复验，当前仓库未找到对应结果。 |
| 正式训练输入、偏好对及完整预处理审计 | 本地未找到正式 SFT、DPO、GRPO 对齐训练 JSONL 和 v1 的 `audit.json`。现有题目划分、训练预算、训练日志导出、偏好构成与奖励汇总已归档。 |
| 探针原始补测及抽查记录 | 逐题拟合状态和探针对照表已归档。历史报告所引 `runs/qwen-probe-backfill/` 抽查原文件未在本地找到。 |

正文数据和历史导出均沿用原有口径。历史文档中的复现命令及原运行绝对路径用于追溯原仓库和运行环境。
