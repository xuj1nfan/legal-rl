# legal-rl 六项修复交付说明

## 1. 范围与结果

已阅读并以根目录 `newplan.md`、`README.md` 为依据完成六项修改。`newplan.md` 未修改；ECI、CCR 的 KL 定义、四象限阈值规则、C/E/Q、基于标准答案概率的 t* 定位及 MAP-GRPO 分流机制保持不变。按要求为训练奖励增加默认结构门控，未修改 GRPO 损失公式。

完整 CPU 测试结果：**35 passed，0 failed，0 skipped，9.31 秒**。没有启动 GPU 测试或正式实验，没有执行 Git 提交或推送。

## 2. 修改总览

| 文件 | 改动摘要 |
| --- | --- |
| `legal_rl/alignment.py` | 按题目聚合正确轨迹梯度；输出状态和轨迹数；验证参考按题目平均；拒绝混入反事实产物 |
| `legal_rl/common.py` | 公共结构校验；统一答案/分隔符解析；完整序列分词及偏移定位与 slow 回退；双任务 Prompt；unknown 指定状态干预 |
| `legal_rl/diagnose.py` | 复用结构规则；CCR 完整分词；嵌套题目级 GroupKFold OOF；保留原拟合/跨集模式 |
| `legal_rl/mechanism.py` | LearnAlign 空对齐度安全赋零；缺字段仍报错；branch 无效诊断赋零 |
| `legal_rl/train.py` | 默认结构奖励门控与显式退出参数；记录 `format_valid_rate` |
| `legal_rl/prepare.py` | `--drop-invalid`；输出去重题目、有效诊断和四象限统计 |
| `legal_rl/intervene.py` | unknown CLI；原/新状态与续写理由；raw 与 normalized 评分；所有输出保留离线标记 |
| `tests/test_cpu.py` | CLI 流程、训练更新、分词边界、OOF 隔离及反事实禁入回归测试；原预算测试显式使用非结构奖励消融 |
| `tests/test_mechanism.py` | LearnAlign 空值/缺字段及 branch 无效题目权重用例 |
| `requirements-dev.txt` | 继承运行依赖并添加 `pytest>=8` |
| `README.md` | 参数、流程、指标口径、分词处理及限制说明 |
| `DELIVERY.md` | 本交付记录 |

`analyze.py` 无需改代码：`select --method conventional` 已共用 `sampling_weight()`。新增 CLI 测试确认其可以处理 `alignment=None` 并排除相应零权重题目。

## 3. 六项实现与边界

### 3.1 LearnAlign 接口与多轨迹聚合

关键接口：

```python
mean_correct_gradient(model, tok, samples, params)  # -> (mean_gradient, usable_count)
align_questions(model, tok, rows, validation)      # -> one row per question ID
sampling_weight(row, method, weights=None)
```

先按全局唯一 `id` 分组，校验同题的 task/text/labels/answer 一致。仅取 `correct is True` 的轨迹，先求题目梯度均值，再与验证参考梯度求余弦；不是对各轨迹余弦直接求均值。验证集也先求每题正确轨迹梯度均值，再按题目均衡平均，避免采样数较多的题目占更大权重。单条轨迹时仍是原有教师强制梯度代理。

每题输出保留输入第一条原始种子及其元数据，并记录 `alignment_total_rollouts`、`alignment_correct_rollouts`：

- 成功：`alignment_status=ok`。
- 无正确轨迹：`alignment=null`，`alignment_status=no_correct_rollout`。
- 有正确标记但其 completion 全为空、无法计算：`alignment=null`，`alignment_status=empty_correct_rollout`。
- 验证集没有任何可用正确轨迹：明确报错，避免对空参考求余弦。

LearnAlign 要求存在 U 和 alignment 两个字段，且 U 不为 null；alignment 为 null 时权重为 0，其余保持 `max(0, U + alignment)`。若全题库都是零权重，训练会报告没有合法可采样题目，不会假装进行更新。多轨迹聚合会检查每一行的离线标记，避免反事实行藏在同题第一条原始种子之后而丢失来源信息。

### 3.2 统一结构规则与训练奖励

关键接口：

```python
structured_slots(completion)    # -> 各槽位结束字符位置，非法时 ValueError
validate_structure(completion) # -> bool
node_prefixes(prompt, completion)
```

要求四个已知标记恰好按 facts → rule → exception → final 各出现一次；三个推理槽位开头必须具有合法 yes/no/unknown 状态及冒号；结论非空。缺失、重复、错序、非法状态都会拒绝。诊断直接复用公共校验，最后探针节点停在 `[final]` 之前。

默认奖励为 `结构合法 AND 预测标签等于标准答案`，对 branch 使用 `fixed + generated_suffix` 做完整校验。仅 `[final] 正确答案` 得零分。`--allow-unstructured-reward` 仅取消结构条件，不会绕过反事实数据拒绝规则。每组日志始终记录 `format_valid_rate`，包括零奖励方差组。

### 3.3 嵌套题目级 OOF

关键接口：

```python
oof_diagnose(rows, vectors, model, tok, folds, seed=42,
             validation_fraction=.25, prior_rows=None,
             target='exception', epsilon=.1)
```

每个 task 独立执行外层 `GroupKFold(K)`，以题目 ID 为 group，同题所有 sample 不跨折。每一外折：

1. 只从外层训练折拿特征和最终预测标签。
2. 在该训练折内部按题目做 layer-train/layer-validation 划分并选层。
3. 用外层训练折拟合该层四个节点的 L2 逻辑回归探针。
4. 仅对该折留出题目执行 `diagnose_row()` 与 `ccr()`，记录从 0 开始的 `oof_fold`。

样本输出保持原输入顺序；无效结构行保留失败状态及 `oof_fold=null`，不伪造指标。题目组数不足 K、K<2、内层类别不全会清晰报错，类别问题包含 task 和外折号。`--prior-data` 仍按计划提供训练类别先验，不用于探针拟合或选层。

`--oof-folds` 可单独使用，也可与 `--fit-probe` 同时使用：后者额外在全量有效数据拟合一份探针并保存，这份探针不会回用于已输出的 OOF 结果。`--oof-folds` 不允许与 `--probe` 同用。原有 `--fit-probe` 单独拟合、`--probe` 跨集诊断模式保留，后者仍拒绝任何拟合/诊断 ID 重叠及模型/adapter 不匹配。

### 3.4 分词、空白与辅助评分

关键接口：

```python
final_parts(completion)                   # -> before, marker_and_separator, answer
final_prefix(prompt_text, completion)      # 保留原空白分隔符
tokenized_boundaries(tokenizer, text, boundaries)  # -> IDs, 各边界 (floor, ceil)
label_logprobs(model, tokenizer, prefix, labels, normalize=True)
ccr(model, tok, prompt, completion, labels=None)
```

`final_parts()`、`parse()`、CCR 共用首个非空答案行规则，兼容单空格、换行和多个空行。Prompt 仍要求生成规范的单空格同一行格式；兼容解析用于真实模型异常输出。

CCR 将 prompt、推理、标记及实际分隔符、答案拼为完整字符串，再编码。fast tokenizer 使用 `return_offsets_mapping`：跨 prompt/推理边界的 token 从推理起始计入，跨推理/标记边界的 token 保守归入被屏蔽推理部分；首个覆盖答案字符的 token 开始计入结论分布。slow tokenizer 对完整编码与边界前缀编码计算最长共同前缀定位，不拼接分段 token 序列；索引必须合法，无法分离出有效标记查询位置时明确报错。

候选评分同样整串编码，保留 `final_prefix()` 的真实分隔符，不再添加硬编码前导空格。BPE 跨答案边界合并的 token 作为首个评分 token。`normalize=False` 保留原始序列对数似然；干预仅用原始的 `score_before/after` 计算 d、C、E、Q。新增 `norm_score_before/after` 是同一候选分数向量的 log-softmax，无额外模型前向，不参与主指标。

### 3.5 五组共同合法题目池

`prepare_rows(..., drop_invalid=False)` 和 CLI `--drop-invalid` 支持仅输出 `diagnostic_status == ok` 的行。stdout JSON 汇总以 ID 去重的总题目数、有效诊断题目数、四象限分布，并给出实际输出行数。

建议先产生一份过滤后的合法题库供五组使用，LearnAlign 再附其梯度特征。未提前过滤时，branch 也会对非 ok 题目赋零权重；对正权重样本仍执行分支前缀校验。过滤不去重多采样轨迹，训练入口依旧要求一题一行，不会默默选择某条诊断轨迹。

### 3.6 双任务引导与干预元数据

`prompt(row, tokenizer)` 根据 task 名是否包含 `nli`（不区分大小写）区分封闭前提 NLI 和罪名要件推理，保留三推理槽位、最终槽位与 yes/no/unknown 三态。

`flip_prefix(prompt_text, completion, slot, unknown_target='skip')` 和 `intervene_row(..., unknown_target='skip')` 支持 unknown 的指定状态：默认跳过；可显式改为 yes/no。已有 yes/no 仍互相反转，unknown 选项不会改变二元反转行为。

干预行始终记录 `original_slot_state`、`flipped_slot_state`、`flipped_slot_reason`。未改动时新状态/理由为 null；续写失败时保留能取得的元数据及失败状态。理由截取到下一个结构槽位标记，便于检查状态与理由是否矛盾。所有干预输出——包括 skip、not_discovery、not_flippable——都带 `offline_intervention=true`，RL 训练拒绝读取；数据准备不会删除该标记。

## 4. CLI 参数清单

| 命令 | 参数 | 默认值 | 行为 |
| --- | --- | --- | --- |
| `legal_rl.train` | `--allow-unstructured-reward` | False | 显式关闭默认格式奖励门控；不关闭反事实禁入 |
| `legal_rl.diagnose` | `--oof-folds K` | 不启用 | K≥2，按 task 做嵌套题目级 OOF |
| `legal_rl.diagnose` | `--fit-probe PATH` | 不保存 | 原单独拟合用途保留；OOF 模式下可额外保存全量探针 |
| `legal_rl.prepare` | `--drop-invalid` | False | 排除非 ok 诊断行，并打印简报 |
| `legal_rl.intervene` | `--flip-unknown {skip,yes,no}` | skip | 对 unknown 跳过或指定新状态 |

示例（路径为占位符，不代表已启动实验）：

```bash
python -m legal_rl.diagnose --model MODEL --rollouts runs/train_seed.jsonl \
  --oof-folds 4 --fit-probe runs/train_probe.pkl --output runs/train_oof.jsonl
python -m legal_rl.prepare --data runs/train_oof.jsonl \
  --drop-invalid --output runs/train_legal_pool.jsonl
python -m legal_rl.intervene --model MODEL --data runs/valid_diagnostic.jsonl \
  --slot exception --flip-unknown yes --output runs/offline_flip.jsonl
python -m legal_rl.train --model MODEL --data runs/train_legal_pool.jsonl \
  --method map --output runs/map
```

最后一条的输入必须是原始合法题库，绝不能换为 `offline_flip.jsonl`。

## 5. 测试执行与证据

实际执行环境：Python 3.11.17、PyTorch 2.6.0+cu124、Transformers 4.51.3、scikit-learn 1.9.1、pytest 9.2.0。CUDA 对测试进程不可见，模型为本地构造的小型 Llama/GPT2，未下载研究模型。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
/data/xujinfan/models/.venv/bin/python -m pytest -q
```

最终日志：

```text
...................................                                      [100%]
35 passed in 9.31s
```

机器上的原始测试输出保存在 `runs/delivery_checks/pytest.log`，`runs/` 按原规则不纳入 Git。另通过 `git diff --check`，确认 `git diff --exit-code -- newplan.md` 无变动。

关键验证包括：

- 多条正确梯度先平均后求余弦；错误种子输出 null 对齐度，并可贯通 alignment → LearnAlign 训练和 conventional select。
- 默认训练的答案捷径得零分、完整轨迹得一分，格式率为 0.5；显式关闭门控后两者都得一分。
- branch 输入混入无效诊断仍正常训练，固定前缀和生成后缀合起来被校验。
- OOF CLI 对 80 题、每题 2 轨迹全量输出；四个训练折各 60 题，额外全量探针为 80 题；逐条断言留出 ID 不在当折拟合 ID 内，同题 sample 的折号一致。
- 小型真实 Llama 的 fast-offset 与 slow-fallback CCR 均接受单行和换行答案；断言模型收到完整序列编码及正确遮挡区间；跨边界合并候选评分与完整序列手算一致。
- unknown skip/yes/no CLI、原/新状态、理由及辅助分数正确；包括 skip 在内的离线输出无法被训练读取，显式非结构奖励也不能绕过。

## 6. 遗留风险与研究者确认项

1. **LearnAlign 仍是梯度代理，不是外部方法的完整动力学拟合复现。** 本次修复接口、聚合和缺值处理，没有将代理重新命名为已完成复现。
2. **Prompt 与边界规则已更新，需要重新生成种子轨迹、拟合探针及生成诊断。** 不要把旧 Prompt 的轨迹/探针和新 Prompt 混用。当前探针只绑定模型/adapter 路径，不校验权重文件内容或 Prompt 指纹。
3. **长尾类别覆盖可能使 OOF 拟合拒绝运行。** 不会用留出题目补类别；研究者需确保每折及其内层划分均有足够预测类别覆盖。外部 `--prior-data` 仍需明确限定为训练数据，NLI 均匀先验与罪名经验先验应分任务配置。
4. **Slow tokenizer 回退是保守处理，不承诺字符边界总能被 token 严格切开。** 对目标模型、中文多字节标签及自定义 4D attention mask 的具体实现仍需核验；不能分离时会报错。本次未重复运行 GPU 或大模型测试。
5. **unknown → yes/no 是指定状态干预，不是逻辑二元反转。** 应单独分层统计；理由字段只提供审计证据，不自动证明法理一致。独立先验和目标/对照槽位仍需预先固定。
6. **合法格式不等于正确推理。** 前缀事实判断未被独立验证，不能宣称所有共享前缀都已验证正确。`rollouts.correct` 仍是标签正确性；训练奖励另有结构条件，收益分析应同时报告格式变化。
7. **公平题库不等于相同实际训练消耗。** 五组权重可使实际正权重子集不同；所有题目零权重会报错。原有预算停止策略、未计入的诊断成本、未接入自动前缀缓存、生成上下文条件下的 NLL gain 口径均未在本次六项修复中改写，仍需按 README 报告限制。
