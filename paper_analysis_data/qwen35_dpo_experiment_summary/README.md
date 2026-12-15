# SLJA 与 LexEval 的 Qwen3.5-4B／9B DPO 数据汇总

[C/E/Q 正式探测结果](CEQ.md)

两套正式 DPO 流程均已完成。SLJA 于 2026-12-06 03:55 UTC 完成，LexEval 于 14:47 UTC 完成。本目录收录 4 次正式 DPO 训练、16 组检查点测试集结果，以及与 SFT 共用的 16 组基座划分测量。0% 复用基座，实际重测的是 25%、50%、100%。原始产物位于 `runs/qwen-dpo/`。

[对应的 SFT 汇总](../qwen35_sft_experiment_summary/README.md) · [直接对照 CSV](tables/sft_dpo_test_comparison.csv) · [来源索引](sources.csv)

## 主要结果

| 数据集 | 模型 | 基座最终准确率 | SFT 100% 最终准确率 | DPO 100% 最终准确率 | DPO 100% 严格准确率 | 最终 DPO − SFT（百分点） | DPO 有效 ECI/CCR | DPO 格式合规率 | DPO 达到 512 Token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SLJA | 4B | 94.25% | 98.63% | 97.25% | 97.25% | -1.38 | 790/800 | 98.75% | 4/800 |
| SLJA | 9B | 97.00% | 99.00% | 97.13% | 97.13% | -1.88 | 787/800 | 6.88% | 759/800 |
| LexEval | 4B | 75.25% | 83.63% | 77.63% | 37.00% | -6.00 | 339/800 | 92.75% | 85/800 |
| LexEval | 9B | 73.75% | 84.50% | 78.63% | 76.25% | -5.88 | 690/800 | 2.63% | 693/800 |

最终准确率在 LexEval 统一使用结论选项恢复规则，覆盖基座、SFT 和 DPO。仅当严格解析失败时，在已有结论标记后的首个非空行读取明确的句首 A–D 选项，允许 `A. …` 等带分隔符的形式。缺失结论标记和无法提取选项的题仍计错，SLJA 沿用严格标签。LexEval 4B 最终 DPO 共恢复 370 个可识别选项，其中 325 个正确，最终准确率为 621/800（77.63%）。严格准确率为 296/800（37.00%）。 [选项恢复统计](tables/lexeval_answer_recovery.csv) · [逐题恢复记录](details/lexeval_recovered_answers.csv.gz)

## 数据与评测口径

| 数据集 | 开发集 | 探针集 | 训练池 | 测试集 | 同题 DPO 偏好对 |
| --- | --- | --- | --- | --- | --- |
| SLJA | 500 | 400 | 3000 | 800 | 2980 |
| LexEval | 500 | 400 | 3883 | 800 | 3636 |

SFT 和 DPO 在同一基座上使用相同的训练题顺序、提示和优选回答。SLJA 的 `hard`、`shortcut`、`anti_relay` 分别为 1,192、894、894 对。LexEval 分别为 1,462、1,087、1,087 对。DPO 的参考策略为冻结基座，β 为 0.1。 [数据划分](tables/dataset_splits.csv) · [偏好对构成](tables/dpo_preferences.csv)

每题温度 0、最多生成 512 个新 Token、种子 42。Qwen 使用 CCR-replay，温度 1.5，指定 11 个位置。CSV 的 `final_accuracy` 为最终准确率，以全部 800 道测试题为分母。`accuracy` 为原始严格准确率。Macro-F1、合法结论覆盖率、ECI、CCR 和四象限沿用原始评估的解析口径。比较表额外给出 SFT、DPO 双方均有效的同题交集均值。格式合规另有独立字段。 [评估代码](../legal_rl/rollouts.py) · [汇总代码](../legal_rl/analyze.py)

[训练 Token 长度预检](tables/training_token_preflight.csv)按实际训练配置和 tokenizer 统计 prompt、chosen、rejected 和拼接后序列长度。响应长度含 EOS。

## DPO 训练与测试集里程碑

四次训练均为两卡数据并行、BF16、LoRA r=16、alpha=32、dropout=0、all-linear、学习率 1e-5、序列上限 4096、梯度累积 1。DPO 优化 Token 包含 chosen 与 rejected 两条回答的后缀，训练期间生成 Token 为 0。Loss 按阶段内全 rank 的样本等权平均。

| 数据集 | 模型 | 训练对 | 优化步 | 优化 Token | 训练时间（分钟） | 峰值显存（GiB） |
| --- | --- | --- | --- | --- | --- | --- |
| SLJA | 4B | 2980 | 1490 | 1207081 | 44.72 | 11.30 |
| SLJA | 9B | 2980 | 1490 | 1207081 | 50.29 | 20.39 |
| LexEval | 4B | 3636 | 1818 | 1478545 | 59.06 | 12.89 |
| LexEval | 9B | 3636 | 1818 | 1478545 | 64.67 | 22.88 |

[训练配置与预算](tables/training_runs.csv) · [各检查点预算](tables/training_budgets.csv) · [分阶段 Loss](tables/training_loss.csv) · [逐样本训练日志](details/training_steps.csv.gz)

| 数据集 | 模型 | 里程碑 | 最终答对/800 | 最终准确率 | 严格准确率 | 严格 Macro-F1 | 有效 ECI | ECI=1 率 | 有效 CCR | CCR-AUC 均值 | CCR_mean 均值 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SLJA | 4B | 0% | 754/800 | 94.25% | 94.25% | 94.64% | 795 | 48.05% | 795 | 15.0062 | 0.157375 |
| SLJA | 4B | 25% | 773/800 | 96.63% | 96.63% | 97.48% | 786 | 66.41% | 786 | 54.9362 | 0.360702 |
| SLJA | 4B | 50% | 776/800 | 97.00% | 97.00% | 97.60% | 790 | 36.46% | 790 | 42.2519 | 0.266947 |
| SLJA | 4B | 100% | 778/800 | 97.25% | 97.25% | 97.85% | 790 | 50.51% | 790 | 26.6763 | 0.220674 |
| SLJA | 9B | 0% | 776/800 | 97.00% | 97.00% | 97.15% | 798 | 61.78% | 798 | 9.4605 | 0.095776 |
| SLJA | 9B | 25% | 782/800 | 97.75% | 97.75% | 97.95% | 797 | 44.42% | 797 | 35.4508 | 0.274557 |
| SLJA | 9B | 50% | 784/800 | 98.00% | 98.00% | 98.36% | 794 | 31.49% | 794 | 55.8156 | 0.426006 |
| SLJA | 9B | 100% | 777/800 | 97.13% | 97.13% | 97.91% | 787 | 60.10% | 787 | 27.4949 | 0.241857 |
| LexEval | 4B | 0% | 602/800 | 75.25% | 74.75% | 75.95% | 778 | 37.28% | 778 | 18.5804 | 0.184344 |
| LexEval | 4B | 25% | 610/800 | 76.25% | 74.50% | 76.89% | 750 | 28.40% | 750 | 151.2626 | 0.935173 |
| LexEval | 4B | 50% | 598/800 | 74.75% | 74.50% | 77.06% | 750 | 34.53% | 750 | 154.5685 | 0.951135 |
| LexEval | 4B | 100% | 621/800 | 77.63% | 37.00% | 51.43% | 339 | 34.51% | 339 | 159.7937 | 0.724910 |
| LexEval | 9B | 0% | 590/800 | 73.75% | 70.50% | 73.66% | 732 | 27.60% | 732 | 19.6726 | 0.184654 |
| LexEval | 9B | 25% | 658/800 | 82.25% | 78.88% | 81.78% | 743 | 25.17% | 743 | 165.0661 | 0.748293 |
| LexEval | 9B | 50% | 652/800 | 81.50% | 81.50% | 82.75% | 776 | 25.90% | 776 | 42.6094 | 0.290166 |
| LexEval | 9B | 100% | 629/800 | 78.63% | 76.25% | 81.90% | 690 | 25.80% | 690 | 78.5379 | 0.378048 |

[完整测量含覆盖率、推理长度与评估耗时](tables/dpo_test_milestones.csv) · [基座各划分和 DPO 总表](tables/rollout_metrics.csv) · [指标分布](tables/metric_distributions.csv) · [LexEval 子集](tables/lexeval_subsets.csv) · [标签指标](tables/label_metrics.csv) · [混淆计数](tables/confusion_counts.csv)

## 基座阈值与四象限迁移

每个模型与数据集沿用基座开发集的有效 CCR-AUC 中位数。有效 ECI 和 CCR 同时具备的题进入四象限，高 CCR 定义为严格超过阈值。`quadrant_counts.csv` 中 0% 的 `test` 行是后续基座分层抽样的计数，逐题文件可通过 `milestone=0`、`split=test`、`quadrant` 与 `question_id` 定位。

| 数据集 | 模型 | 开发集有效 CCR | CCR-AUC 阈值 |
| --- | --- | --- | --- |
| SLJA | 4B | 496/500 | 8.39991535899652 |
| SLJA | 9B | 496/500 | 4.067413913975579 |
| LexEval | 4B | 486/500 | 14.114645771218203 |
| LexEval | 9B | 459/500 | 14.229667573251799 |

| 数据集 | 模型 | 里程碑 | Discovery | Formal justification | Justification | Bypass | 未分类 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SLJA | 4B | 0% | 240 | 137 | 245 | 173 | 5 |
| SLJA | 4B | 25% | 152 | 205 | 317 | 112 | 14 |
| SLJA | 4B | 50% | 206 | 71 | 217 | 296 | 10 |
| SLJA | 4B | 100% | 217 | 89 | 310 | 174 | 10 |
| SLJA | 9B | 0% | 184 | 229 | 264 | 121 | 2 |
| SLJA | 9B | 25% | 264 | 152 | 202 | 179 | 3 |
| SLJA | 9B | 50% | 386 | 134 | 116 | 158 | 6 |
| SLJA | 9B | 100% | 202 | 146 | 327 | 112 | 13 |
| LexEval | 4B | 0% | 270 | 119 | 171 | 218 | 22 |
| LexEval | 4B | 25% | 494 | 196 | 17 | 43 | 50 |
| LexEval | 4B | 50% | 405 | 210 | 49 | 86 | 50 |
| LexEval | 4B | 100% | 195 | 100 | 17 | 27 | 461 |
| LexEval | 9B | 0% | 262 | 108 | 94 | 268 | 68 |
| LexEval | 9B | 25% | 522 | 140 | 47 | 34 | 57 |
| LexEval | 9B | 50% | 317 | 122 | 79 | 258 | 24 |
| LexEval | 9B | 100% | 316 | 97 | 81 | 196 | 110 |

[阈值及数据哈希](tables/base_ccr_thresholds.csv) · [各组四象限计数](tables/quadrant_counts.csv) · [迁移矩阵](tables/quadrant_migrations.csv) · [同题正确性迁移](tables/test_paired_accuracy.csv) · [逐点 CCR 分布](tables/ccr_curve_positions.csv)

## 逐题数据与来源

| 文件 | 内容 |
| --- | --- |
| [SLJA／4B](details/slja-qwen35-4b-rollouts.jsonl.gz) · [SLJA／9B](details/slja-qwen35-9b-rollouts.jsonl.gz) | 每份 7,100 行，包含基座四划分及 DPO 的三个测试检查点。 |
| [LexEval／4B](details/lexeval-qwen35-4b-rollouts.jsonl.gz) · [LexEval／9B](details/lexeval-qwen35-9b-rollouts.jsonl.gz) | 每份 7,983 行，另保留子集和题组标识。 |
| [测试集逐题迁移](details/test_migrations.jsonl.gz) | 12,800 条原始逐题迁移与 16 条原始汇总。 |
| [训练日志](details/training_steps.csv.gz) | 13,232 条逐样本训练记录，含 rank、Loss、优化 Token、偏好对类型和源行号。 |
| [配置、预算及数据审计](details/source_metadata.json) · [来源索引](sources.csv) | 保留运行状态、协议、数据审计、路径、文件大小、SHA-256 及适用时的 JSONL 行数。 |

逐题数据保留 ECI、P0、CCR 曲线、四象限、槽位边界、格式状态和生成上限标记。用 `milestone`、`split` 和 `question_id` 关联样本，`source_line` 从 1 起，可结合 `rollout_metrics.csv` 的源路径查阅原题、完整生成及 Token ID。CSV 为带 BOM 的 UTF-8。

## 检查点线性探针

每组使用与 SFT 相同的 400 道 probe 题。0% 复用基座生成和拟合，4B 的两个 100% 检查点复用已核验的历史实验。其余检查点从保存的权重补测，新生成使用同一套贪心参数进行批量推理。按题组分训练和选层验证集，使用 exception 节点选择层，再拟合 start、facts、rule、exception 四个探针。探针集答对题数和 Macro-F1 按金标和原始严格解析计算，选层准确率按符合拟合条件的模型最终标签计算。

[拟合覆盖与验证结果](tables/probe_fits.csv) · [逐层验证](tables/probe_layers.csv) · [各节点拟合器](tables/probe_nodes.csv) · [标签覆盖与训练先验](tables/probe_label_counts.csv) · [逐题纳入与排除](details/probe_questions.csv.gz) · [补充来源与哈希](tables/probe_sources.csv)

C/E/Q、决定性法律条件响应和无关扰动一致性仍待测。 [行为产物状态](tables/behavior_status.csv) · [三方法实验覆盖对照](../reports/qwen35_experiment_coverage.md)
