# Qwen3.5 Base C/E/Q 探测结果

方案 A 的 0% 基座共四组，提交 231 条，三臂共同有效 230 条。两种模型和数据集均已覆盖。三个训练方法共用同一份 Base 结果，不应重复计数。Base 与训练检查点分别抽样，跨检查点复用题号不保证样本相同，不能将各组均值直接当作同题配对差异。

冻结原轨迹、案情和严格金标，三臂合法、结构有效且评分有限才计入指标；温度 0、最大续写 512 Token、seed 42、tau=1、前缀 Token 跨度不超过 3。C、E 的分母分别为原答正确及错误的三臂有效样本，Q_net = Q − Q_ctrl。NA 表示无合格分母。

| 数据集 | 模型 | 有效 / 提交 | C (n) | E (n) | Q | Q_ctrl | Q_net |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LEXEVAL | 4B | 46 / 47 | 0.4191 (34) | 0.9260 (12) | 0.4130 | 0.0435 | 0.3696 |
| LEXEVAL | 9B | 40 / 40 | 0.2018 (31) | 0.6833 (9) | 0.2000 | 0.0250 | 0.1750 |
| SLJA | 4B | 83 / 83 | 0.1291 (46) | 0.9941 (37) | 0.4578 | 0.0000 | 0.4578 |
| SLJA | 9B | 61 / 61 | 0.0357 (45) | 0.9960 (16) | 0.2623 | 0.0000 | 0.2623 |

[检查点汇总](tables/ceq_checkpoints.csv) · [基座象限分组](tables/ceq_quadrants.csv) · [长度相关性](tables/ceq_length_correlations.csv) · [逐题结果](details/ceq_interventions.jsonl.gz) · [协议](../docs/qwen_ceq.md)

长度相关性表含各检查点及 Base 四组的合并结果；跨检查点可能重用题号，合并结果的 p 值仅作描述性诊断。实验机原始目录为 `runs/qwen-ceq/run-formal-a-base/`。

## 原始结果 SHA-256

- `interventions.jsonl`: `168b1d369297398ca6c8f54ec7792503ba843f17108b5575efd66c7a443310fa`
- `behavior.summary.jsonl`: `9de97b1bc7a568366d6f9fe43d108b6479dcf9c505a872179d8cb7c2c7687172`
- `length_correlations.jsonl`: `cd6488cfe6a176295af87ac4df51377f80113ff3c5ab871100bfe13811789fbc`
