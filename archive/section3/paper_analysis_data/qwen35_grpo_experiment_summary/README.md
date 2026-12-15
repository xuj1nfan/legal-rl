# SLJA 与 LexEval 的 Qwen3.5-4B／9B GRPO 数据汇总

[C/E/Q 正式探测结果](CEQ.md)

两套 GRPO 流程均已完成。SLJA 于北京时间 2026 年 12 月 9 日 06:02 完成，LexEval 于 12 月 11 日 14:43 完成。本目录收录四次训练、16 组测试集检查点结果和 16 组共用基座划分测量。0% 复用基座，25%、50%、100% 在各自检查点重测。原始运行产物位于 `runs/qwen-grpo/`。

[SFT 汇总](../qwen35_sft_experiment_summary/README.md) · [DPO 汇总](../qwen35_dpo_experiment_summary/README.md) · [来源索引](sources.csv)

## 最终检查点准确率

| 数据集 | 模型 | 基座最终 | SFT 最终 | DPO 最终 | GRPO 最终 | GRPO 严格 | GRPO 格式合规率 | GRPO 有效 ECI/CCR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SLJA | 4B | 94.25% | 98.63% | 97.25% | 99.13% | 99.13% | 99.88% | 796/800 |
| SLJA | 9B | 97.00% | 99.00% | 97.13% | 98.50% | 98.50% | 100.00% | 798/800 |
| LexEval | 4B | 75.25% | 83.63% | 77.63% | 80.63% | 80.63% | 99.38% | 795/800 |
| LexEval | 9B | 73.75% | 84.50% | 78.63% | 84.50% | 84.50% | 99.75% | 798/800 |

LexEval 的最终准确率沿用 DPO 汇总的结论恢复规则。严格解析失败时，在结论标记后的首个非空行提取明确的句首 A–D 选项，允许 `A. …` 等分隔写法。基座、SFT、DPO 和 GRPO 都使用同一规则，以全部 800 题为分母。SLJA 沿用严格标签。CSV 中 `final_accuracy` 为最终准确率，`accuracy`、Macro-F1、ECI、CCR 和四象限沿用原始严格评估。三方法对照表也提供三者机制指标均有效的同题交集。 [同题三方法对照](tables/sft_dpo_grpo_test_comparison.csv) · [LexEval 恢复统计](tables/lexeval_answer_recovery.csv)

## 训练与奖励

训练从同一基座出发，沿用 SFT 和 DPO 的同题训练顺序、提示与金标。每款模型双卡 BF16、LoRA rank 16，学习率为 1e-5。每道训练题构成一个组，按温度 0.8 采样 8 条轨迹，微批次为 1。合法且正确的选项得 1.0，合法且结构合规再得 0.2。相对基座的 KL 权重为 0.04，同奖组的策略优势为零。 [训练配置](tables/training_runs.csv) · [训练数据划分](tables/dataset_splits.csv)

[训练 Token 长度预检](tables/training_token_preflight.csv)按实际训练配置和 tokenizer 统计 prompt，以及 prompt 加上单条轨迹最大生成预算的序列长度。

| 数据集 | 模型 | 训练题 | 优化步 | 生成 Token | 训练耗时（小时） | 峰值分配（GiB） | 同奖组比例 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SLJA | 4B | 2980 | 1490 | 2,476,825 | 38.57 | 10.22 | 91.17% |
| SLJA | 9B | 2980 | 1490 | 2,554,742 | 39.30 | 19.27 | 94.46% |
| LexEval | 4B | 3636 | 1818 | 3,200,852 | 52.35 | 10.88 | 73.29% |
| LexEval | 9B | 3636 | 1818 | 3,143,789 | 50.68 | 20.26 | 77.50% |

奖励表按 rank 和里程碑记录阶段及累计的组数、轨迹数、奖励桶、正确率、合法率和格式奖励率。同奖比例以题组为分母。一组有八条轨迹，预算里的训练样本按题组计数。峰值分配采用原预算中的 PyTorch 指标。 [奖励统计](tables/training_rewards.csv) · [检查点预算](tables/training_budgets.csv) · [训练 Loss](tables/training_loss.csv) · [逐组训练日志](details/training_steps.csv.gz)

## 锁定测试集评估

每题贪心生成，温度 0，最多 512 个新 Token，种子 42。CCR 使用位置匹配的 CCR-replay，温度 1.5，指定 11 个采样点。ECI 和 CCR 的汇总使用各自有效样本。

| 数据集 | 模型 | 里程碑 | 最终答对/800 | 最终准确率 | 严格准确率 | 严格 Macro-F1 | ECI=1 率 | CCR-AUC 均值 | CCR_mean 均值 | 有效 CCR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SLJA | 4B | 0% | 754/800 | 94.25% | 94.25% | 94.64% | 48.05% | 15.0062 | 0.157375 | 795 |
| SLJA | 4B | 25% | 788/800 | 98.50% | 98.50% | 98.68% | 66.62% | 11.8308 | 0.126939 | 797 |
| SLJA | 4B | 50% | 788/800 | 98.50% | 98.50% | 98.62% | 62.78% | 11.7336 | 0.121586 | 798 |
| SLJA | 4B | 100% | 793/800 | 99.13% | 99.13% | 99.37% | 75.75% | 9.5920 | 0.105187 | 796 |
| SLJA | 9B | 0% | 776/800 | 97.00% | 97.00% | 97.15% | 61.78% | 9.4605 | 0.095776 | 798 |
| SLJA | 9B | 25% | 785/800 | 98.13% | 98.13% | 98.43% | 61.13% | 7.8383 | 0.080508 | 795 |
| SLJA | 9B | 50% | 788/800 | 98.50% | 98.50% | 98.81% | 61.89% | 8.0208 | 0.080075 | 795 |
| SLJA | 9B | 100% | 788/800 | 98.50% | 98.50% | 98.63% | 63.66% | 7.5851 | 0.077747 | 798 |
| LexEval | 4B | 0% | 602/800 | 75.25% | 74.75% | 75.95% | 37.28% | 18.5804 | 0.184344 | 778 |
| LexEval | 4B | 25% | 626/800 | 78.25% | 78.25% | 78.62% | 35.81% | 18.8791 | 0.191417 | 793 |
| LexEval | 4B | 50% | 642/800 | 80.25% | 80.25% | 80.49% | 36.18% | 21.5201 | 0.218377 | 796 |
| LexEval | 4B | 100% | 645/800 | 80.63% | 80.63% | 80.90% | 37.23% | 20.4636 | 0.192959 | 795 |
| LexEval | 9B | 0% | 590/800 | 73.75% | 70.50% | 73.66% | 27.60% | 19.6726 | 0.184654 | 732 |
| LexEval | 9B | 25% | 657/800 | 82.13% | 82.13% | 82.16% | 27.63% | 18.5162 | 0.172560 | 800 |
| LexEval | 9B | 50% | 656/800 | 82.00% | 82.00% | 82.00% | 26.75% | 18.9731 | 0.177622 | 800 |
| LexEval | 9B | 100% | 676/800 | 84.50% | 84.50% | 84.61% | 28.70% | 16.9830 | 0.157928 | 798 |

[检查点总表](tables/grpo_test_milestones.csv) · [基座与 GRPO 各划分](tables/rollout_metrics.csv) · [指标分布](tables/metric_distributions.csv) · [LexEval 子集](tables/lexeval_subsets.csv) · [标签指标](tables/label_metrics.csv) · [混淆计数](tables/confusion_counts.csv) · [解析失败原因](tables/final_label_failures.csv)

## 基座阈值与四象限迁移

按数据集和模型锁定基座开发集有效 CCR-AUC 的中位数。高 CCR 采用严格大于阈值，四象限要求单题 ECI 和 CCR 均有效。基座测试集的 `milestone=0`、`split=test` 记录保存了后续四象限分层抽样所需的题号、题组和象限。

| 数据集 | 模型 | 开发集有效 CCR | CCR-AUC 阈值 |
| --- | --- | --- | --- |
| SLJA | 4B | 496/500 | 8.39991535899652 |
| SLJA | 9B | 496/500 | 4.067413913975579 |
| LexEval | 4B | 486/500 | 14.114645771218203 |
| LexEval | 9B | 459/500 | 14.229667573251799 |

| 数据集 | 模型 | 里程碑 | Discovery | Formal justification | Justification | Bypass | 未分类 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SLJA | 4B | 0% | 240 | 137 | 245 | 173 | 5 |
| SLJA | 4B | 25% | 133 | 194 | 337 | 133 | 3 |
| SLJA | 4B | 50% | 155 | 153 | 348 | 142 | 2 |
| SLJA | 4B | 100% | 89 | 172 | 431 | 104 | 4 |
| SLJA | 9B | 0% | 184 | 229 | 264 | 121 | 2 |
| SLJA | 9B | 25% | 171 | 200 | 286 | 138 | 5 |
| SLJA | 9B | 50% | 154 | 186 | 306 | 149 | 5 |
| SLJA | 9B | 100% | 145 | 184 | 324 | 145 | 2 |
| LexEval | 4B | 0% | 270 | 119 | 171 | 218 | 22 |
| LexEval | 4B | 25% | 242 | 122 | 162 | 267 | 7 |
| LexEval | 4B | 50% | 283 | 131 | 157 | 225 | 4 |
| LexEval | 4B | 100% | 260 | 111 | 185 | 239 | 5 |
| LexEval | 9B | 0% | 262 | 108 | 94 | 268 | 68 |
| LexEval | 9B | 25% | 268 | 98 | 123 | 311 | 0 |
| LexEval | 9B | 50% | 264 | 84 | 130 | 322 | 0 |
| LexEval | 9B | 100% | 220 | 61 | 168 | 349 | 2 |

[阈值及哈希](tables/base_ccr_thresholds.csv) · [象限计数](tables/quadrant_counts.csv) · [迁移矩阵](tables/quadrant_migrations.csv) · [基座到 GRPO 正误迁移](tables/test_paired_accuracy.csv) · [逐点 CCR 汇总](tables/ccr_curve_positions.csv)

## 逐题档案

| 文件 | 内容 |
| --- | --- |
| [SLJA 4B](details/slja-qwen35-4b-rollouts.jsonl.gz) · [SLJA 9B](details/slja-qwen35-9b-rollouts.jsonl.gz) | 每份 7,100 条，含基座四划分和 GRPO 的三次测试评估。 |
| [LexEval 4B](details/lexeval-qwen35-4b-rollouts.jsonl.gz) · [LexEval 9B](details/lexeval-qwen35-9b-rollouts.jsonl.gz) | 每份 7,983 条，含子集、题组和生成上限标记。 |
| [逐题测试迁移](details/test_migrations.jsonl.gz) | 12,800 条迁移记录和 16 条检查点汇总。 |
| [选项恢复记录](details/lexeval_recovered_answers.csv.gz) | 恢复预测、金标、题号和对应源行号。 |
| [训练逐组日志](details/training_steps.csv.gz) | 13,232 组，含 8 条轨迹的奖励分量、优势、Loss 和 Token 预算。 |
| [运行元数据](details/source_metadata.json) · [来源 CSV](sources.csv) | 配置、评估协议、分组阈值、数据审计、路径和 SHA-256。 |

逐题记录保留 ECI、P0、CCR 曲线、象限、槽位边界和结构状态。原题及完整模型输出可按 `rollout_metrics.csv` 中的源路径和逐题记录的 `source_line` 查找。CSV 使用带 BOM 的 UTF-8。

## 检查点线性探针

每组使用与 SFT 相同的 400 道 probe 题。0% 复用基座生成和拟合，25%、50% 和 100% 从保存的权重补测，新生成使用同一套贪心参数进行批量推理。按题组分训练和选层验证集，使用 exception 节点选择层，再拟合 start、facts、rule、exception 四个探针。探针集答对题数和 Macro-F1 按金标和原始严格解析计算，选层准确率按符合拟合条件的模型最终标签计算。

[三方法探针对照](tables/sft_dpo_grpo_probe_comparison.csv) · [拟合覆盖与验证结果](tables/probe_fits.csv) · [逐层验证](tables/probe_layers.csv) · [各节点拟合器](tables/probe_nodes.csv) · [标签覆盖与训练先验](tables/probe_label_counts.csv) · [逐题纳入与排除](details/probe_questions.csv.gz) · [补充来源与哈希](tables/probe_sources.csv)

C/E/Q、决定性法律条件响应和无关扰动一致性仍待测。 [行为产物状态](tables/behavior_status.csv) · [三方法实验覆盖对照](../reports/qwen35_experiment_coverage.md)
