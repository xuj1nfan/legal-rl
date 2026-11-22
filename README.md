# 法律推理机制诊断与 MAP-GRPO

当前实现以 [newplan.md](newplan.md) 的四阶段主实验为准，`code_artifact.md` 仅作旧设计留档。支持罪名预测与法律 NLI 的独立诊断、离线翻转验证、四象限调度和五组训练对照。尚未运行实际研究模型或获得实验结论。

所有模型命令默认 `--device cpu`，不会自动选择 GPU。GPU 运行时显式指定 `--device cuda:0`，并用 `CUDA_VISIBLE_DEVICES` 限定所用卡。需要 Python 3.10+，按 `requirements.txt` 安装依赖。CPU 单元测试不下载模型：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
```

## 数据与输出协议

输入为 JSONL，参考 `examples/data.jsonl`：`id` 全局唯一，`task` 标识任务，`text` 是案情或封闭前提与假设，`labels` 是固定顺序的完整标签，`answer` 是标准答案。罪名任务需自行确保单被告及无答案泄漏。使用互不重叠的训练、探针拟合、验证和测试题目；同题的所有轨迹必须属于同一划分。

模型输出固定槽位：`[facts] yes: ...`、`[rule] no: ...`、`[exception] unknown: ...`、`[final] 标签`。状态仅允许 yes/no/unknown。奖励只判断最终标签是否严格有效且正确，格式错误记零分。探针诊断还要求三个槽位完整且顺序正确。

## 阶段一：行为变化与机制诊断

先在独立验证集上比较基座和标准 GRPO。以下命令中的 MODEL、数据和输出路径均为占位符；实际实验耗时较长，当前无需执行。

```bash
python -m legal_rl.train --model MODEL --data data/train.jsonl --output runs/standard --method standard --steps 1000
python -m legal_rl.rollouts --model MODEL --data data/valid.jsonl --output runs/base_valid.jsonl --temperature 0
python -m legal_rl.rollouts --model MODEL --adapter runs/standard --data data/valid.jsonl --output runs/grpo_valid.jsonl --temperature 0
python -m legal_rl.analyze transitions --base runs/base_valid.jsonl --grpo runs/grpo_valid.jsonl --output runs/transitions.jsonl
```

`transitions` 统计“基线错 → GRPO 对”的有效离散状态翻转率和分母。根据验证数据预先确定各任务的 target/control 槽位；状态未变化不等于已经证明“只有措辞变化”，仍需文本核验。下面以 exception 为 target 示范。

每个任务各有独立的线性探针。拟合集内部按题目分为 layer-train / layer-validation，选取末槽位验证准确率最高的层，再在完整拟合集上分别拟合 start、facts、rule、exception 四个 L2 逻辑回归探针。每个内部划分须覆盖所有标签，否则明确报错。探针目标是模型自身最终预测，非标准答案。诊断数据必须与探针拟合题目 ID 完全不重叠；基座与训练后模型分别拟合并绑定模型/adapter 路径。

```bash
python -m legal_rl.rollouts --model MODEL --data data/probe.jsonl --output runs/base_probe.jsonl --temperature 0
python -m legal_rl.diagnose --model MODEL --rollouts runs/base_probe.jsonl --fit-probe runs/base_probe.pkl --output runs/probe_excluded.jsonl --prior-data data/train.jsonl
python -m legal_rl.diagnose --model MODEL --rollouts runs/base_valid.jsonl --probe runs/base_probe.pkl --output runs/base_diagnostic.jsonl --target-slot exception
```

对 GRPO 模型重复上述命令，并始终使用对应的 `--adapter`。长尾任务通过 `--prior-data` 指定训练集类别先验；不提供则所有任务均使用均匀先验。如果 NLI 采用均匀先验、罪名采用经验先验，请分任务拟合/诊断。旧版 pkl 不兼容，须重新拟合。

节点 start 是完整 prompt 的末 token，后续节点为各推理槽位末尾，最后节点严格早于第一个 `[final]` token。ECI 使用预测标签概率，按计划减去类别基线、分母下限 0.1、截断至 [0,1]。保存 `probe_confidence` 和标准答案对应的 `gold_confidence` 两条概率轨迹。

CCR 对实际生成结论逐 token 教师强制前向，计算完整词表分布的 KL(full || blocked)，再对结论 token 取平均。4D 因果掩码禁止结论标记及结论位置访问推理文本，保留原始输入和合法的结论前缀；不删除文本、不改变位置编号。默认 eager attention。测试覆盖微型 Llama；正式运行前仍须在目标模型架构验证其对自定义 4D mask 的支持。

## 阶段二：离线翻转与对齐边界

本阶段与训练输入分离。分别对 target、control 槽位运行，保留四象限样本，避免只分析发现逻辑池而无法检验边界。

```bash
python -m legal_rl.prepare --data runs/base_diagnostic.jsonl --output runs/valid_grouped.jsonl
python -m legal_rl.intervene --model MODEL --data runs/valid_grouped.jsonl --slot exception --tau 1 --output runs/flip_trajectories.jsonl
python -m legal_rl.analyze aggregate-flips --data runs/flip_trajectories.jsonl --output runs/flip_questions.jsonl
```

干预保持案情不变，翻转 yes/no 状态并删除该槽位旧理由，再续写；unknown 或格式异常保留并记录状态。对照评分来自原始轨迹，两侧都在 `[final]` 后相同候选标签评分位置计算标准答案的序列对数似然。`d=tanh((s0-sf)/tau)`；`C=r[d]+`、`E=(1-r)[-d]+`、`Q=I(pred_f != pred_0)`。聚合按任务、题目、干预槽位求有效轨迹均值，报告总数与有效数；无效轨迹不按零响应计入。训练器拒绝带有离线干预标记的输入。

使用前后实际 GRPO 模型的多次 rollout 估计采样成功率跃迁；加 `rollouts --score-labels` 可记录标准答案 NLL，通过 `prepare --before ... --after ...` 得到 `gain` 和 `loss_gain`。`loss_gain` 是给定各自生成推理的结论 NLL 降幅，并非参数更新的因果效应；若需固定上下文验证损失，应额外设计匹配评估。

```bash
python -m legal_rl.prepare --data runs/flip_questions.jsonl --before runs/base_valid_samples.jsonl --after runs/grpo_valid_samples.jsonl --output runs/flip_gains.jsonl
python -m legal_rl.analyze correlate --data runs/flip_gains.jsonl --output runs/correlations.jsonl
```

相关性按任务、槽位和四象限分别计算 Spearman，附有效题目数、题目 bootstrap 95% 区间及全局 BH 多重比较校正。不允许将同题多轨迹作为独立题目输入相关性分析。相关性不能代替因果证据。

## 阶段三、四：纯前向准备与五组训练

训练池诊断使用一题一条未翻转种子轨迹，使用独立拟合的固定探针。无需做阶段二翻转，也无需动态重训探针。

```bash
python -m legal_rl.rollouts --model MODEL --data data/train.jsonl --samples 1 --output runs/train_seed.jsonl
python -m legal_rl.diagnose --model MODEL --rollouts runs/train_seed.jsonl --probe runs/base_probe.pkl --target-slot exception --output runs/train_diagnostic.jsonl
python -m legal_rl.prepare --data runs/train_diagnostic.jsonl --output runs/train_prepared.jsonl
```

`prepare` 按预先固定的阈值分为 discovery（低 ECI、高 CCR）、formal_justification（高、高）、justification（高、低）和 bypass（低、低）。默认 ECI 阈值 .8、CCR 阈值 .01，可调整后固定。无法诊断的题目不进入机制调度池。

分水岭为标准答案概率相邻跳变绝对值最大的槽位；全部变化小于 .05 时回退 `--target-slot`。正确、错误种子都可定位。固定前缀止于分水岭的起始标记，保留此前完整槽位，不保留分水岭的状态和理由。它是种子前缀，不代表已经独立验证每个事实判断正确。

| `train --method` | 选题 | 生成方式 |
| --- | --- | --- |
| `standard` | 均匀随机 | 整链 |
| `learnalign` | 预先计算的 U + alignment 非负权重 | 整链 |
| `gating` | 四象限权重 | 整链 |
| `branch` | 全池均匀，不看象限 | 每题按 t* 分支 |
| `map` | 四象限权重 | 仅 discovery 按 t* 分支，其余整链 |

默认四池权重依次为 1、.7、.1、0，均为可配置相对抽样权重，实际比例也取决于池大小。使用 `--weight-discovery`、`--weight-formal-justification`、`--weight-justification`、`--weight-bypass` 调整。`C/E/Q` 不影响任何机制权重。`analyze select --method mechanism` 也仅使用四象限权重。

LearnAlign 保留为独立特征基线：先用训练集多次采样计算 `U=4p(1-p)`，再用 `alignment` 模块得到与独立验证集教师强制 LoRA 梯度的余弦代理。它不是完整复现外部 LearnAlign 动力学拟合，也不是真实 GRPO 单题更新梯度。该方法缺少 U 或 alignment 会明确报错；完整 MAP 方法不依赖该模块。

五组共用同一原始题库、基座及采样/优化超参数，LearnAlign 数据另加所需特征。示例单组命令：

```bash
python -m legal_rl.train --model MODEL --data runs/train_prepared.jsonl --output runs/map_seed42 --method map --seed 42 --steps 10000 --group-size 4 --token-budget 1000000 --update-budget 1000
```

修改 method 和输出目录即可运行其他组；branch 组要求每题具备有效诊断与种子前缀，数据排除规则必须统一报告。为跨任务实验建议按任务分别训练/评估。

损失保持标准组内优势、逐 token 裁剪策略比率，无参考模型 KL；仅对新生成后缀 token 计损失。全对/全错的零方差组记录采样成本并跳过优化器更新。temperature 对生成和重算概率保持一致，不使用 top-k/top-p 截断。每组共享前缀，但当前 Transformers 后端不提供跨组持久化自动前缀缓存；计划中的推理引擎加速需后续接入支持该能力的后端。

`--steps` 是最大采样组数，`--token-budget` 是生成后缀 token 硬上限，`--update-budget` 是优化器更新硬上限，任一先到即停止，因此并不保证各组最终用满两个预算。末组按剩余 token 预算缩短生成上限。保存 `config.json`、逐组 `train.jsonl`、`summary.json` 和 LoRA；日志包含象限、分支标记、奖励、零方差情况及累计生成 token/更新数。诊断和 LearnAlign 特征计算成本不在生成预算内，须单独报告。

最终在互不重叠的测试集上对多个随机种子运行 `rollouts`，汇总准确率、有效格式率及实际计算成本。当前没有自动化多种子实验编排与跨种子结果报告；不涉及 newplan.md 第五节的训练后行为类型动态迁移分析。
