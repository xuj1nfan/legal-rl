# 第 3 节最终数据清单

本清单索引 [最终研究计划](real_plan.md) 可复用的冻结数据。主体为 SLJA 与 LexEval、Qwen3.5-4B 与 9B、基座及 SFT／DPO／GRPO。每个任务的锁定测试集有 800 题。40 组共 32,000 条检查点记录。局部行为使用 1,029 条重打分和 33 个已核验的同题配对。下表编号沿用 [历史第 3 节稿](archive/section3/section3.md)。

## 正文主表

| 编号与用途 | 精确数据路径 | 写作口径 |
| --- | --- | --- |
| 表 3-1 数据与训练配置 | [训练预算](qwen35_section3_supplement_summary/tables/training_budgets.csv) · [SLJA 划分](data/SLJA/manifest.json) · [LexEval 划分](data/LexEval/manifest.json) | 正式对齐训练题数 SLJA 2,980、LexEval 3,636。检查点预算中的基座行按方法复用。 |
| 表 3-2 严格准确率、Macro-F1、ECI、CCR 与长度（3.6.3） | [40 组完整主表](qwen35_section3_supplement_summary/tables/section3_main_metrics.csv) | 终点展示筛选 milestone 为 0 或 100。各指标使用各自有效分母。IQR 为 Q3 减 Q1。 |
| 表 3-3 早期—最终准确率精确分解（3.6.2） | [16 组准确率分解与区间](qwen35_section3_supplement_summary/tables/section3_accuracy_decomposition.csv) | 800 道普通测试题，p01 和 p10 都除以 800。变化量相对对应基座。案件级配对 bootstrap 5,000 次。CSV 中比例以 0–1 存储。 |
| 表 3-4 事实、规范、例外槽位的面积和方向（3.3.3） | [三槽位统计](qwen35_section3_supplement_summary/tables/section3_slot_direction.csv) | 120 行，三槽位面积用原 KL 曲线积分。金标方向使用实际边界 Full／Blocked 概率，槽内变化用两端的 Full 概率差。覆盖率以各组 800 题为分母。 |
| 表 3-5 局部编辑重打分的 C/E/Q 汇总（3.4.2） | [最终重打分表](qwen35_section3_supplement_summary/tables/section3_ceq_final_rescored.csv) | 40 组、1,029 条有效。S1 为 924、S0 为 105。分别报告按原提交和三臂原有效记录计算的覆盖率，提供有符号均值、C/E/Q 及改错修复比例。 |
| 表 3-6 基座与训练终点的同题 C/E/Q（3.4.2） | [最终同题阶段表](qwen35_section3_supplement_summary/tables/section3_ceq_final_paired.csv) | 24 个方法和条件组。285 次尝试、33 对有效，S1 为 30 对、S0 为 3 对。以尝试数为覆盖率分母，空指标记 NA。 |
| 表 3-7 DPO 双口径与异常诊断 | [12 组双口径表](qwen35_section3_supplement_summary/tables/dpo_dual_protocol.csv) · [LexEval 4B 终点 CCR 选样差异](qwen35_section3_supplement_summary/tables/dpo_lexeval4b_ccr_selection.csv) | 正文用 100% 四组，其余为阶段跟踪。恢复只适用于归档的 LexEval 句首选项规则，SLJA 两列相同。输出长度与推理长度分别报告。 |

## 附表与附图数据

| 图表用途 | 精确数据路径 | 取数约定 |
| --- | --- | --- |
| ECI、CCR-AUC、CCR-mean 与长度随检查点变化 | [40 组完整主表](qwen35_section3_supplement_summary/tables/section3_main_metrics.csv) · [同题配对变化表](qwen35_section3_supplement_summary/tables/paired_statistics.csv) | 按任务、规模、方法绘制 0／25／50／100%。准确率分解的正式区间取表 3-3。 |
| CCR 过程曲线及标准答案支持方向 | [实测进度桶](qwen35_section3_supplement_summary/tables/section3_gold_curve.csv) · [实测槽位边界](qwen35_section3_supplement_summary/tables/section3_slot_direction.csv) | 过程图用 mean_kl、gold_delta_mean 和 bucket_n。槽位图用 area_nat_token_mean、gold_delta_start／end、full_gold_change_mean 和有效分母。 |
| 基座阈值与四象限分布、迁移热图或桑基图 | [基座阈值](qwen35_sft_experiment_summary/tables/base_ccr_thresholds.csv) · [象限指标](qwen35_section3_supplement_summary/tables/metrics.csv) · [迁移矩阵](qwen35_section3_supplement_summary/tables/quadrant_migrations.csv) | 图中的迁移使用 n，按起始象限归一化用 rate。按基座或当前分组取 grouping 列。 |
| 三种方法的共同有效题比较 | [共同题汇总](qwen35_section3_supplement_summary/tables/common_cohort.csv) | 以 comparison_milestone 对齐三法和基座，分母为该阶段共同有效题数。 |
| 终点 KL 与全过程 CCR 的关系或排序 | [相关与前十分位重叠](qwen35_section3_supplement_summary/tables/section3_endpoint_ccr_comparison.csv) · [组均值排序](qwen35_section3_supplement_summary/tables/section3_endpoint_ccr_ranks.csv) | 终点取原曲线 d(L)，在同一批有效题上比较。相关性衡量题目排序，组均值名次在任务与规模内计算。 |
| 阻断通路核验 | [阻断核验表](qwen35_section3_supplement_summary/tables/isolation_checks.csv) | 16 个基座和终点组合，分别查空前缀、推理前缀替换、输入变化。 |
| DPO 错误类型柱图、长度分布与案例 | [分布与计数](qwen35_section3_supplement_summary/tables/dpo_failure_types.csv) · [长度及分组](qwen35_section3_supplement_summary/tables/dpo_dual_protocol.csv) · [五条结构案例](qwen35_section3_supplement_summary/tables/dpo_failure_examples.csv) · [诊断说明](qwen35_section3_supplement_summary/DPO_DIAGNOSIS.md) | strict_label 和 template 各自为互斥分类，overlapping_flags 可以重叠。案例行号从相应的原始 DPO 终点评测 JSONL 第 1 行计。 |
| C/E/Q 及条件分母图 | [检查点重打分](qwen35_section3_supplement_summary/tables/section3_ceq_final_rescored.csv) · [同题阶段比较](qwen35_section3_supplement_summary/tables/section3_ceq_final_paired.csv) | 两表分别为各组统计和共同可编辑同题统计。附上 S1、S0 及覆盖率。 |

## 冻结来源与纯 CPU 复现

| 来源 | 仓库相对位置 | 内容 |
| --- | --- | --- |
| 本地锁定测量缓存 | runs/section3-supplement/measurement_questions.jsonl | 32,000 条早期标签、最终标签、案件 ID、机制指标及槽位边界。 |
| 本地原始轨迹和曲线 | runs/section3-archive/runs/ | 基座与各检查点的原 test.jsonl，包括生成输出、Token ID 和逐点 Full／Blocked 分布。DPO 路径形如 runs/section3-archive/runs/qwen-dpo/lexeval/evaluation/4b/checkpoint-100/test.jsonl。 |
| 历史 LexEval 恢复选项 | [冻结逐题记录](qwen35_dpo_experiment_summary/details/lexeval_recovered_answers.csv.gz) | 恢复选项通过 dataset、model、method、milestone、question_id 与原题对齐。 |
| 本地重打分读出 | runs/section3-supplement/ceq-runs/ 下的 manifest 指定目录中的 readouts/legacy/ | 1,029 条已经核验的读出。目录由 runs/section3-supplement/manifest.json 的 ceq_output 字段指定。 |
| 公开冻结行为结果 | [1,029 条的组统计](qwen35_section3_supplement_summary/tables/ceq_rescored.csv) · [33 对的阶段统计](qwen35_section3_supplement_summary/tables/ceq_paired_partial.csv) | 两份文件保持原字节。最终表保留原统计并补列覆盖率或条件分母。 |
| 文件校验 | [结果元数据及 CSV SHA-256](qwen35_section3_supplement_summary/metadata.json) | 可按文件验证归档及最终导出。 |

从仓库根目录运行以下两个只读缓存分析命令，可重新导出 CSV 和 Markdown 汇总。使用包含 NumPy、SciPy 的现有 Python 环境。

    python -m scripts.diagnose_section3_dpo
    python -m scripts.analyze_section3_offline

[离线统计汇总](qwen35_section3_supplement_summary/FINAL_OFFLINE_RESULTS.md) · [第 3 节历史归档](archive/section3/README.md)
