# 法律推理数据 JSONL

每行是一个 UTF-8 JSON 对象。ID 使用稳定的字符串。训练和评测的同一道题使用相同的 `question_id`，一个案件下的不同题可以有独立题号，并共享 `case_id`。同题的多条训练轨迹共享 `question_id`，各自使用唯一的 `sample_id`。同一个题目或案件只能出现在 `train`、`probe`、`dev`、`test` 中的一个划分。已有基准数据可用 `id` 作为旧版题号。

先划分原始题目，再生成各方法的数据。划分脚本保留同题、同案记录的分组。训练 YAML 可提供 `other_splits: {probe: data/probe.jsonl, dev: data/dev.jsonl, test: data/test.jsonl}`，启动时会核对实际输入与这些划分的题号、案件号。

```bash
python -m legal_rl.splits --input data/questions.jsonl --output data/splits \
  --fractions 0.7 0.1 0.1 0.1 --seed 42
```

## 评测

| 字段 | 类型及含义 |
| --- | --- |
| `question_id` | 字符串。每题一行，同题各检查点复用相同 ID。兼容旧字段 `id`。 |
| `case_id` | 可选字符串。同案不同问与有共同来源的变体使用同一个键。 |
| `task_type` | `charge_prediction`（单被告单罪名）或 `legal_mcqa`（四选一）。兼容旧字段 `task`。 |
| `text` | 字符串。事实、任务问题以及选择题的四个选项，按 A/B/C/D 顺序写在题干里。 |
| `labels` | 有序字符串数组。选择题固定为 `["A","B","C","D"]`，罪名任务在数据构建前锁定完整合法罪名表及顺序。全任务各题和划分共用。 |
| `answer` | 字符串，必须是 `labels` 的成员。 |
| `split` | 建议显式写 `probe`、`dev` 或 `test`。 |

```jsonl
{"question_id":"cail-001","case_id":"case-001","task_type":"charge_prediction","text":"<单被告案件事实>","labels":["盗窃罪","诈骗罪"],"answer":"盗窃罪","split":"test"}
{"question_id":"mcqa-001","task_type":"legal_mcqa","text":"<核验过的案情和设问>\nA. <选项>\nB. <选项>\nC. <选项>\nD. <选项>","labels":["A","B","C","D"],"answer":"B","split":"dev"}
```

罪名集示例只演示字段。实际实验填入预先锁定的候选集。多变体行为实验可另附带 `pair_id`、`pair_kind`、`pair_side` 和 `verification_source`。

## 训练

三种方法共用 `sample_id`、`question_id`、`task_type`、`prompt`。可填写 `case_id`、`split`（若填写须为 `train`）。`prompt` 是未经 chat template 包装的用户文本，包含题目、合法标签和四槽位要求。可以用 `legal_rl.common.prompt_text(row)` 复用评测模板，传入 `task`、`text`、`labels` 字段。训练器统一渲染模型对应 chat template。

```text
[事实要素] yes: 简短理由
[规范匹配] yes: 简短理由
[例外/抗辩审查] no: 简短理由
[最终结论] A
```

前三个槽位各有一个 `yes`、`no` 或 `unknown` 状态，接冒号和理由。最后一个槽位只填合法标签。写 JSONL 时用 JSON 的 `\n` 编码换行。

| 方法 | 专用必填字段 | 含义 |
| --- | --- | --- |
| SFT | `response` | 一条正确的四槽位 assistant 响应。只计算响应与结束 Token 的损失。 |
| DPO | `chosen`、`rejected` | 同一题目的两条不同四槽位响应。选择偏好明确且经过核验的成对数据。 |
| GRPO | `labels`、`answer` | 固定合法集合及金标。在线采样生成响应，格式奖励和结果正确性奖励分别记录。 |

```jsonl
{"sample_id":"sft-001","question_id":"q001","task_type":"legal_mcqa","prompt":"<用户文本>","response":"[事实要素] yes: 理由一\n[规范匹配] yes: 理由二\n[例外/抗辩审查] no: 理由三\n[最终结论] A"}
{"sample_id":"dpo-001","question_id":"q001","task_type":"legal_mcqa","prompt":"<用户文本>","chosen":"[事实要素] yes: 理由一\n[规范匹配] yes: 理由二\n[例外/抗辩审查] no: 理由三\n[最终结论] A","rejected":"[事实要素] no: 理由四\n[规范匹配] no: 理由五\n[例外/抗辩审查] no: 理由六\n[最终结论] B"}
{"sample_id":"grpo-001","question_id":"q001","task_type":"legal_mcqa","prompt":"<用户文本>","labels":["A","B","C","D"],"answer":"A","initial_eci":1,"initial_ccr_auc":0.43,"initial_quadrant":"formal_justification"}
```

`initial_eci` 为 0、1 或 null。 `initial_ccr_auc` 为非负有限数或 null。 `initial_quadrant` 为 `discovery`、`formal_justification`、`justification`、`bypass` 或 null。三个字段均可省略。YAML 的 `quadrants` 按象限选取子集，`quadrant_weights` 按给定相对权重有放回抽样，省略的象限权重为 0。两项均省略时，每轮均匀打乱后遍历数据。保留基座评测协议和按任务锁定的开发集阈值，供重建这些派生字段。

[合成样例](mock/) 每个文件有 8 行，包括独立的开发集和测试集。样例规则仅用于验证训练、序列化和评测链路。
