# SLJA 单被告罪名预测训练包

本数据用于《Rethinking Post-Training in Legal Reasoning》的罪名预测任务。训练输入为清洗后的案情和固定候选，输出为四槽位推理与标准罪名。原始三段论用于主体核对及离线复核。数据按案件划分，并通过候选词泄漏、精确重复和 SimHash 近重复审计。[SLJA 原始论文](https://aclanthology.org/2023.emnlp-main.864/)

## 文件与样本量

| 文件 | 数量 | 用途 |
| --- | ---: | --- |
| `train.jsonl` | 3,000 题 | 冻结的训练题池，每罪名 300 题 |
| `probe.jsonl` | 400 题 | 探针拟合 |
| `dev.jsonl` | 500 题 | 协议调试与阈值确定 |
| `test.jsonl` | 800 题 | 锁定测试 |
| `grpo.jsonl` | 3,000 题 | GRPO 和 PRIME 的题干与结果标签 |
| `sft.jsonl` | 2,989 条 | 通过格式、标准罪名和 200–600 字符检查的 SFT 轨迹 |
| `dpo.jsonl` | 2,980 对 | 已配对的 DPO 优选和负样本 |
| `sft_dpo_aligned.jsonl` | 2,980 条 | 与 DPO 同题、同序的 SFT |
| `grpo_sft_dpo_aligned.jsonl` | 2,980 题 | 与 DPO 同题、同序的 GRPO 和 PRIME 输入 |
| `manifest.json` | | 固定候选、选类规则、划分配额和数据哈希 |
| `audit_report.json` | | 划分与数据一致性审计 |
| `training_report.json` | | 全量 SFT 和 DPO 验收、负样本配比与长度统计 |

## 训练字段

- SFT 读取 `prompt` 和 `response`。以 `prompt` 构造输入，只对目标 `response` 做监督。
- DPO 读取共享的 `prompt` 以及 `chosen`、`rejected`。三类负样本数量为 1,192 / 894 / 894，严格为 4∶3∶3。正负平均长度相对差为 3.96%。
- GRPO 或 PRIME 读取 `prompt`、`labels` 和 `answer`。候选顺序以各行的 `labels` 为准。结果校验比较 `[最终结论]` 标题下的唯一罪名。PRIME 的过程奖励由训练器提供。
- 所有数据使用 UTF-8 JSONL，主键为 `question_id`。做同题对比时使用 DPO 的 2,980 题，并为 SFT、GRPO 和 PRIME 读取对应的对齐文件。

自动验收覆盖四槽位、状态标签、答案、长度、配比和题目对齐。定向错误论证的法律质量可独立抽检。
