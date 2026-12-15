# Qwen3.5 C/E/Q 启动说明

## 准备方案 A 母本

正式样本来自 SLJA 和 LexEval 的锁定测试集，覆盖 Qwen3.5-4B、9B 的基座及 SFT、DPO、GRPO 的 25%、50%、100% 检查点，共 40 组。每条记录绑定一个检查点的一条原轨迹。各组根据自身的严格结论正误和可用槽位分别抽样。每个数据集和模型共享基座开发集冻结的 CCR-AUC 阈值和随机题序。相同题号可跨检查点重用，每组都独立复核原轨迹中的目标槽位。

默认给 C 和 E 各设 48 条候选，四个基座象限各目标 12 条。象限缺额由同极性其他象限按轮补足。全组某一极性不足 48 条时，保留该极性所有符合结构条件的轨迹，并在覆盖清单记录可用数量。合规的反事实回填及三臂续写会进一步减少实际分母。

```bash
bash scripts/run_qwen_ceq.sh prepare --formal
```

默认输出 `runs/qwen-ceq/formal-a/`。LexEval 剔除规则见 [题目清洗记录](../data/ceq_lexeval_exclusions.json)。准备阶段核对上游本地副本、发布包和锁定测试视图的题干、选项及金标，再在抽样前排除已确认的题号。原评测结果和上游金标保留。前 160 条测试标注留在历史目录，正式回填从新的母本开始。

- `mother.jsonl` 是待标注母本，含原案情 `text`、完整原轨迹 `completion`、目标槽 `slot`、槽位原文 `orig`、金标 `answer`、原预测 `prediction`、正确性 `r_i` 和指定极性 `polarity`。原预测答对为 `adv`，答错为 `fix`。
- `tok_orig` 是真实 tokenizer 对完整原始续写前缀的计数，包含 chat template、题干和截至目标槽尾的原轨迹。`tok_slot_orig` 单独给出目标槽文本的 Token 数供改写参考。
- `candidates.jsonl` 保留加载权重和追溯历史轨迹所需的内部字段。`coverage.json` 记录各组正误与象限分层人数、排除原因及来源哈希。`lexeval_exclusions.jsonl` 保存剔除理由和上游校验信息。

## 启动探索性试跑

历史探索性试跑使用 `runs/qwen-ceq/prepared/`，并在 `runs/qwen-ceq/pilot/pilot.summary.jsonl` 留存结果。

```bash
bash scripts/run_qwen_ceq.sh pilot --dataset slja --model 4b --method base --take 2 --gpus 0
```

## 强模型回填和 CPU 校验

回填逐行提供 `candidate_id`、`flip`、`ctrl` 及 `source`。两个理由字段均为单行正文，`source` 记录模型版本或复核标识。脚本按原槽格式自动处理状态。翻转要改变指定的关键法律判断，措辞对照保留该判断和确定性强弱。保留案情和其他法律命题，避免补入事实或直接宣告最终选项。缺少可证实的目标槽、金标依据不足，或原答错但该槽已作出正确判断时，可以提交 `candidate_id` 和 `skip_reason`。

### 用 Codex 回填

使用已通过 ChatGPT 登录的 Codex CLI，在项目根目录执行一条命令。

```bash
bash scripts/run_qwen_ceq.sh codex-backfill --model gpt-6.1-terra --reasoning-effort medium
```

命令用 GPT-6.1 Terra 的 Medium 推理档，直接读取 `runs/qwen-ceq/formal-a/bulk-backfill/` 中的 2,991 条待处理记录，并保留已复核的 5 条。脚本逐批写入结果，运行 CPU 校验，并带着实测长度自动返修一轮。中断后执行同一条命令即可续跑。最终结果位于 `runs/qwen-ceq/formal-a/codex-backfill/`，`accepted.jsonl` 是通过校验的记录，`retry.jsonl` 是待复核或返修的记录。

### 合并已有的回填文件

若已有手动回填的 JSONL，可放到 `runs/qwen-ceq/formal-a/backfill-results/`。合并时按 `candidate_id` 对齐并校验，记录缺失及冲突。

```bash
bash scripts/run_qwen_ceq.sh batch-backfill collect \
  --pack runs/qwen-ceq/formal-a/bulk-backfill \
  --results runs/qwen-ceq/formal-a/backfill-results \
  --output runs/qwen-ceq/formal-a/backfill-round-1
```

以本轮 `carry.jsonl` 保留已通过机械校验的记录及明确跳过的题目，`validation/retry.jsonl` 提供失败原因和可用的实测长度。下一轮从待处理题目重新打包。需要重新审查主动跳过的记录时，先在供下一轮使用的 `carry.jsonl` 副本中移除所选 ID。

```bash
bash scripts/run_qwen_ceq.sh batch-backfill pack \
  --ready runs/qwen-ceq/formal-a/backfill-round-1/carry.jsonl \
  --feedback runs/qwen-ceq/formal-a/backfill-round-1/validation/retry.jsonl \
  --output runs/qwen-ceq/formal-a/backfill-retry-1
```

### 校验规则

校验默认使用 `--max-tok-diff 3`。三臂完整前缀的最大 Token 数减最小 Token 数须至多为 3。校验也检查缺项、重复 ID、重复原文及槽位格式。它记录翻转和对照相对于原始前缀的有符号 Token 差，给出总体及各组均值和分布。两臂的总体有符号均值均以 0 为目标。建议按 `length_balance_retry.jsonl` 提供的实测目标 Token 数定向重写并复验。

```bash
bash scripts/run_qwen_ceq.sh validate \
  --prepared runs/qwen-ceq/formal-a \
  --backfill runs/qwen-ceq/formal-a-backfill.jsonl \
  --output runs/qwen-ceq/formal-a-validation \
  --max-tok-diff 3
```

`accepted.jsonl` 收录通过检查的记录。`retry.jsonl` 记录未通过的输入、缺失或主动跳过的题目、失败原因及可得的实测 Token 数。`validation.summary.json` 记录验收和长度统计。语义方向以及对照是否保持判断仍须检查，格式和 Token 数由脚本验证。

## 确认后启动正式评测

以下脚本选中 Qwen3.5 4B 和 9B 在 SLJA、LexEval 上的 SFT、DPO、GRPO 检查点。每种训练包含 25%、50%、100% 阶段，共 36 组。输入是 Codex 回填的 `accepted.jsonl`，结果写到 `runs/qwen-ceq/run-formal-a-trained/`。

```bash
bash scripts/run_qwen_ceq_trained.sh
```

加上 `--dry-run` 可在 CPU 上检查样本、容差和作业计划。脚本默认使用 GPU 0–3，可通过 `--gpus` 选择可用卡。中断后可用同一命令续跑。

固定原始轨迹和严格标签，只续写状态翻转与措辞对照。三臂都在最终标签前评分，主表使用三臂均合法、结构有效且评分有限的同题交集。原始正误决定 C/E 分母，`Q_net = Q - Q_ctrl`。续写默认温度 0、每臂最多 512 个新 Token、种子 42、`tau=1`。用相同命令可续跑，调整参数或样本时使用新输出目录。

- `interventions.jsonl` 逐题保存 `tok_orig`、`tok_flip`、`tok_ctrl`、`delta_flip`、`delta_ctrl` 和三臂有效状态。
- `behavior.summary.jsonl` 记录 C/E/Q、对照翻转、净翻转、有效分母、覆盖率，以及提交样本和三臂有效样本的有符号长度统计。
- `length_correlations.jsonl` 在三臂共同有效样本上，对 `delta_flip` 与 `sf - s0`、Q，以及 `delta_ctrl` 与 `sctrl - s0`、`Q_ctrl` 做 Pearson 与 Spearman 检验。另报告两种编辑长度差与 `sf - sctrl`、`Q_net` 的相关性。提供全体、每检查点及极性分组结果，小样本或常量项用 `null` 表示。跨检查点重复题号会影响独立性，汇总 p 值用于描述性诊断。
