# Gemma 4 E4B-it LexEval 消融对照

本目录汇总 `google/gemma-4-E4B-it` 的 Base、SFT 和 GRPO 对照。正式运行使用种子 42，共 10 个评测组、5,900 条检查点记录。开发集每组 500 题，覆盖 Base 以及 SFT、GRPO 的 25%、50%、100% 检查点。测试集每组 800 题，覆盖 Base 和两个训练终点。各检查点使用同一拆分内的固定题目、金标和候选顺序，两个训练方法共用一组 Base。

## 测试集结果

| 检查点 | 严格准确率 | Macro-F1 | 起点准确率 | ECI（有效题） | CCR-AUC（均值） | CCR-mean（均值） | CCR 有效题 | 金标支持差（过程均值） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base 0% | 49.375% | 0.5566 | 63.000% | 75.80%（628） | 78.7981 | 0.7698 | 646 | +0.3329 |
| SFT 100% | 67.375% | 0.6806 | 67.625% | 76.97%（786） | 96.8375 | 0.4497 | 800 | +0.0099 |
| GRPO 100% | 67.625% | 0.6784 | 68.250% | 85.55%（796） | 45.0368 | 0.4032 | 800 | +0.0021 |

两个训练终点的严格准确率分别比 Base 高 18.00 和 18.25 个百分点。SFT 有 186 题由错转对、42 题由对转错，GRPO 分别为 167 题和 21 题。以均有有效 CCR 曲线的 646 道测试题配对，SFT 和 GRPO 的 CCR-mean 分别比 Base 低 0.3125 和 0.3611。这些结果来自一次单种子、单模型的 LexEval 运行。

## 评测与统计口径

- 贪心续写，上限 512 Token。ECI 与 CCR 的起点评分共用 `[最终结论]` 锚点和固定候选。CCR 使用 `CCR-masked`，全局层和滑窗层同时屏蔽评分锚点及候选预测位置到推理段的注意力边，保留原生滑窗。CCR 温度为 1.5，曲线在 11 个取整后的 Token 位置采样并去重。 [运行脚本](../scripts/run_gemma4_lexeval.py) · [指标实现](../legal_rl/rollouts.py)
- 严格准确率、Macro-F1 和起点准确率使用整个拆分，非法最终标签计错。ECI 为严格最终标签在起点评分中并列或独占第一的比例，分母是合法最终标签。CCR-AUC 是沿 Token 位置积分的 Full 与 Blocked 候选分布 KL 散度，CCR-mean 为每题的 CCR-AUC 除以推理长度。两项 CCR 汇总均使用有效曲线。测试集 Base 合法最终标签有 628 条，有效 CCR 曲线有 646 条。
- 金标支持差为 Full 与 Blocked 的金标对数概率之差，概率下限为 `1e-12`。过程均值先按 Token 位置逐题积分，再除以推理长度。配对表按题号匹配，并对每个指标取两侧均有效的交集。`delta_mean` 为目标检查点减来源检查点。`NA` 表示指标或字段不适用。
- SFT 和 GRPO 均使用 BF16、LoRA 和 3,636 次训练题呈现，各完成 1,818 个优化步。GRPO 每题采样 8 条轨迹。预算表的 100% 行取最终预算，其他行取对应检查点预算。`gpu_wall_time_sec` 为进程间的最大墙钟秒数，`peak_vram_gb` 按 GiB 记录单进程峰值。 [模型配置](../configs/models/gemma4_e4b.yaml) · [预算实现](../legal_rl/budget.py)
- 本次归档的正式结果是 Gemma E4B-it 的 ECI 和 CCR 测量。Gemma 12B 仅有配置和微型模型的隔离验证记录，正式运行目录未发现 Gemma C/E/Q 三臂结果。 [隔离验证记录](../archive/section3/reports/intervention_isolation.md)

## 数据文件

| 文件 | 内容 |
| --- | --- |
| [检查点指标](tables/checkpoint_metrics.csv) | 10 组开发集与测试集指标、覆盖数和推理长度 |
| [同题配对变化](tables/paired_changes.csv) | 各训练检查点相对同拆分 Base，以及 SFT 与 GRPO 两个终点之间的变化 |
| [训练预算](tables/training_budgets.csv) | SFT 和 GRPO 各 4 个检查点的步数、Token 数、耗时、显存和采样诊断 |
| [逐题评测](details/lexeval_measurements.jsonl.gz) | 5,900 条精简记录，含题号、标签、起点与终点概率、完整 Full/Blocked 曲线及有效状态。发布包省略原始案情、生成文本和可解码的生成 Token ID |
| [运行来源](provenance.json) | 输入、模型、原始评测和预算文件的 SHA-256，以及训练配置与软件版本 |
| [发布文件校验和](SHA256SUMS) | 在本目录运行 `sha256sum -c SHA256SUMS` 可核验 |

原始运行位于 `runs/gemma4-e4b-lexeval/`。训练时记录的 Git 基础提交为 `628da79d1efe96e0e9786f9207f84f08cb4a65af`，当时还有工作区差异，运行来源文件保留了其哈希。已核对当前仓库中的运行脚本和冻结方案与实验记录的 SHA-256 一致。
