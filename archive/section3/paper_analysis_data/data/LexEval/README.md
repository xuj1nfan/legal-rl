# LexEval 四选一法律问答训练包

本数据用于《Rethinking Post-Training in Legal Reasoning》的法律单选任务。每题恰有四个不同选项，标准答案为 A、B、C、D 之一。保留原选项顺序，按原正确位置等量抽样。各划分通过按题分组、精确去重和 SimHash 近重复审计。`meta.subset` 记录 LexEval 原子集，可用于分层分析。[LexEval 数据卡](https://huggingface.co/datasets/CSHaitao/LexEval)

## 文件与样本量

| 文件 | 数量 | 用途 |
| --- | ---: | --- |
| `train.jsonl` | 4,000 题 | 冻结的训练题池，每个正确答案位置各 1,000 题 |
| `probe.jsonl` | 400 题 | 探针拟合 |
| `dev.jsonl` | 500 题 | 协议调试与阈值确定 |
| `test.jsonl` | 800 题 | 锁定测试 |
| `grpo.jsonl` | 4,000 题 | GRPO 和 PRIME 的题干与结果标签 |
| `sft.jsonl` | 3,737 条 | 通过四槽位、答案及 200–600 字符检查的监督轨迹 |
| `dpo.jsonl` | 3,730 对 | 已配对的 DPO 优选和负样本 |
| `sft_dpo_aligned.jsonl` | 3,730 条 | 与 DPO 同题、同序的 SFT |
| `grpo_sft_dpo_aligned.jsonl` | 3,730 题 | 与 DPO 同题、同序的 GRPO 和 PRIME 输入 |
| `manifest.json` | | 固定候选、划分配额及数据文件哈希 |
| `audit_report.json` | | 划分与数据一致性审计 |
| `training_report.json` | | 全量 SFT 和 DPO 的验收、配比和长度统计 |

## 使用方式

- SFT 使用 `prompt` 作为输入，并监督 `response`。响应采用事实要素、规范匹配、例外／抗辩审查和最终结论四槽位。
- DPO 使用共享的 `prompt`、`chosen` 和 `rejected`。实质混淆、结论替换和草率例外审查分别为 1,492、1,119 和 1,119 对，严格为 4∶3∶3。逐对长度差均在 ±15% 内，正负平均长度相差 2.59%。
- GRPO 或 PRIME 使用 `prompt`、`labels` 和 `answer`。按行内 `labels` 的顺序评分，从 `[最终结论]` 后提取唯一字母，与 `answer` 比较。PRIME 的过程奖励由训练器提供。
- 数据使用 UTF-8 JSONL，主键为 `question_id`。做同题对比时，以 DPO 的 3,730 题为共同题池，让 SFT、GRPO 和 PRIME 读取各自的对齐文件。
