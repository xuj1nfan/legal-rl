# A–G 法律评测集转换报告

## 修改

- `legal_rl/convert_benchmarks.py` 将 A–G 原始 JSONL 转为统一任务、标签和答案，输出逐条剔除原因；ContractNLI 的 17 个标准子任务使用命题映射补全缺失的假设句，未知且没有命题的子任务被过滤。题干已有命题时予以保留。
- 罪名和外部罪名表均去除 ASCII 方括号；`--charge-labels` 接受 JSON 字符串数组。`--max-chars` 可截断 SCM 文本。
- `--min-task-samples` 默认 0，即不因样本量过滤任务；设置正整数后，低于阈值的任务会写入剔除清单。样本量阈值不能保证各类预测或 OOF 分组覆盖。
- `legal_rl/common.py` 按任务选择提示语义，保留四行协议。`tests/test_cpu.py` 覆盖转换、命题补全、过滤、标签与提示路由。

## 本次转换（--min-task-samples 0）

```bash
python -m legal_rl.convert_benchmarks archive/legacy/legal_reasoning_100/*.jsonl --output archive/legacy/runs/reproduction/benchmarks/converted.jsonl --dropped archive/legacy/runs/reproduction/benchmarks/dropped.jsonl
```

```text
case_5choice: 6 {"A": 1, "B": 1, "C": 2, "D": 2}
case_multi_choice: 8 {"ABCD": 1, "ABD": 3, "ACD": 1, "AD": 1, "BC": 1, "CD": 1}
case_single_choice: 46 {"A": 12, "B": 7, "C": 14, "D": 13}
judgment_charge: 94 {"交通肇事": 13, "危险驾驶": 18, "合同诈骗": 1, "妨害公务": 1, "容留他人吸毒": 2, "寻衅滋事": 2, "强奸": 1, "抢劫": 1, "拐卖妇女、儿童": 1, "拒不支付劳动报酬": 1, "挪用资金": 1, "掩饰、隐瞒犯罪所得、犯罪所得收益": 1, "放火": 1, "故意伤害": 9, "故意杀人": 1, "故意毁坏财物": 2, "敲诈勒索": 1, "盗窃": 18, "诈骗": 1, "赌博": 1, "走私、贩卖、运输、制造毒品": 10, "重大责任事故": 1, "非法吸收公众存款": 1, "非法拘禁": 1, "非法持有、私藏枪支、弹药": 1, "非法捕捞水产品": 1, "非法经营": 1, "非法行医": 1}
legal_interp_rel: 21 {"Irrelevant": 12, "Relevant": 9}
legal_interp_yn: 71 {"No": 43, "Yes": 28}
qa_multi_choice: 19 {"ABC": 5, "ABCD": 3, "AC": 4, "ACD": 2, "AD": 1, "BC": 2, "BCD": 1, "BD": 1}
qa_single_choice: 42 {"A": 11, "B": 8, "C": 11, "D": 12}
qa_yn: 23 {"No": 13, "Yes": 10}
rule_ucc: 1 {"Common Law": 1}
rule_yn: 92 {"No": 33, "Yes": 59}
similar_scalr: 10 {"0": 2, "1": 3, "2": 3, "4": 2}
similar_scm: 90 {"B": 49, "C": 41}
Retained: 523/700 (74.71%)
```

剔除 177 条：开放或数值题 142，损坏或不支持的数字选项 11，其他非封闭答案 9，缺少完整选项 9，非 CAIL 判决 5，多罪名 1。逐条原因记录在本地归档的 `runs/benchmarks/dropped.jsonl`。保留的 22 条 ContractNLI 样本均有命题标记。

## ContractNLI 抽样

```json
[
  {
    "id": "B-002",
    "text": "[Clause]\n5. The Confidential Information shall remain at all times the property of the Company.  No rights to use, license, or otherwise exploit the Confidential Information are granted to the Recipient, by implication or otherwise, by virtue of Confidential Information being made available to the Recipient or any of the Recipient’s Representatives.\n\n[Hypothesis]\nAgreement shall not grant Receiving Party any right to Confidential Information.\n\nDoes the clause entail the hypothesis? (Yes / No)",
    "labels": [
      "Yes",
      "No"
    ],
    "answer": "Yes"
  },
  {
    "id": "B-010",
    "text": "[Clause]\n1. In consideration of the disclosure of Proprietary Information by the Disclosing Party, the Receiving Party hereby agrees:  (iv) not to copy or reverse engineer any such Proprietary Information.\n\n[Hypothesis]\nReceiving Party may create a copy of some Confidential Information in some circumstances.\n\nDoes the clause entail the hypothesis? (Yes / No)",
    "labels": [
      "Yes",
      "No"
    ],
    "answer": "No"
  }
]
```

## 验证与限制

`/data/xujinfan/models/.venv/bin/python -m pytest -q`：42 项通过，1 项 PEFT 警告。未执行模型 rollout 或训练；探针诊断需要足够的有效 rollout、问题组及预测类别。UCC 默认保留 1 条，无法独立完成 OOF 诊断。部分其他 LegalBench 记录也可能缺少具体判断命题，需从源数据补齐；SCM 截断可能损失关键信息。
