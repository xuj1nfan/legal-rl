# 法律推理机制测量与后训练

当前研究的唯一执行依据是 [最终研究计划](real_plan.md)。P0.1–P0.4 使用现有实验数据在 CPU 上完成，无需启动新的模型训练。数据字段与示例见 [JSONL Schema](data/README_SCHEMA.md)。

SLJA 和 LexEval 上 Qwen3.5-4B／9B 的检查点测量、线性探针及逐题指标见 [SFT](qwen35_sft_experiment_summary/README.md)、[DPO](qwen35_dpo_experiment_summary/README.md)、[GRPO](qwen35_grpo_experiment_summary/README.md) 和 [三种方法的实验覆盖](archive/section3/reports/qwen35_experiment_coverage.md)。局部法律槽位翻转的启动命令见 [C/E/Q 说明](docs/qwen_ceq.md)。

[冻结数据清单](FINAL_DATA_INVENTORY.md)列出 P0 可复用的数据和复现入口。[离线统计汇总](qwen35_section3_supplement_summary/FINAL_OFFLINE_RESULTS.md)和 [DPO 诊断](qwen35_section3_supplement_summary/DPO_DIAGNOSIS.md)记录已有结果。旧计划、章节稿、图表和阶段报告见 [第 3 节历史归档](archive/section3/README.md)。

## 运行 P0 CPU 分析

从仓库根目录使用包含 NumPy 和 scikit-learn 的 Python 环境运行。

```bash
python -m scripts.run_research_p0 --output runs/research-p0-local
python -m scripts.run_p05_ccr_audit --p0 runs/research-p0-local
```

现有运行结果见 [P0.1–P0.4 摘要与 CSV](runs/research-p0/REPORT.md) 和 [P05 正误切片核验](runs/research-p0/p05/P05_ccr_correctness_audit.md)。正式运行默认执行 5,000 次案件级配对 bootstrap。复跑前按[冻结数据清单](FINAL_DATA_INVENTORY.md)准备本地曲线和测量缓存。重复运行时给 `--output` 指定新的目录。

## 开发测试

```bash
python -m pip install -r requirements-dev.txt
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m pytest -q
PYTHON_BIN=python bash scripts/smoke_test_train_and_eval.sh runs/post-training-smoke
```

冒烟脚本使用本地生成的微型 Gemma 4，默认在 CPU 运行。SFT、DPO 和 GRPO 分别训练两步并评测四个检查点。两步时 25% 和 50% 均落在第 1 步。设 `SMOKE_DEVICE=cuda` 可在选定 GPU 上复跑，并核验预算中的 GPU 耗时和峰值显存。

## 机制评测

| 模型配置 | 对照 |
| --- | --- |
| [gemma4_e4b.yaml](configs/models/gemma4_e4b.yaml) | `google/gemma-4-E4B-it` 与 `Qwen3.5-4B` |
| [gemma4_12b.yaml](configs/models/gemma4_12b.yaml) | `google/gemma-4-12B-it` 与 `Qwen3.5-9B` |

Qwen 配置为 `qwen35-4b.yaml` 和 `qwen35-9b.yaml`。各 YAML 的 `model` 可填本地目录或 Hugging Face Model ID，也可用 `--model` 覆盖。原 Llama 配置位于 [历史配置](archive/legacy/configs/models/)。

评测和训练都在聊天模板中传入 `enable_thinking=False`，保留模板生成的原生控制标记，包括关闭思考时所需的空通道。结构化轨迹从渲染完毕的 prompt 后开始计数。 [Gemma 4 E4B 模板](https://huggingface.co/google/gemma-4-E4B-it/raw/main/chat_template.jinja) · [Gemma 4 12B 模板](https://huggingface.co/google/gemma-4-12B-it/raw/main/chat_template.jinja)

```bash
python -m legal_rl.rollouts --model-config configs/models/gemma4_e4b.yaml \
  --mechanism --temperature 0 --measure-points slots --device cuda:0 \
  --data data/test.jsonl --output runs/gemma4-e4b/CCR-masked.jsonl

python -m legal_rl.rollouts --model-config configs/models/qwen35-4b.yaml \
  --mechanism --temperature 0 --measure-points 11 --device cuda:0 \
  --data data/test.jsonl --output runs/qwen35-4b/CCR-replay.jsonl
```

- ECI 在生成用 prompt 的末 Token 评分，输出 `eci`、`is_tie`、`early_rank`、`margin_0`、`p0_y_hat` 和按 `labels` 排列的 `p0`。并列第一中的最终标签计 1。非法最终标签进入失败分母。
- 冻结版 Gemma 4 LexEval 运行通过 `--eci-start anchored` 使用 `[最终结论]` 锚点。`p0` 与 CCR 的第一个 Full 节点共用候选评分。非法最终标签仍保存 `p0`、起点首选及正误，ECI 留空，并按可定位的推理边界计算 CCR。输出保存 11 个原始采样位置、去重后的实际曲线及有符号金标支持差。`--eci-start legacy` 保留历史 ECI 口径。
- 候选 verbalizer 为一个空格加原始标签，各候选固定 Token 序列的对数概率求和，候选 Token 序列存在前缀包含时全体追加 EOS。默认温度为 1.5。候选编码长度不等时提示，通过 `--length-norm` 运行敏感性分析。
- CCR 在真实推理前缀后追加固定 `[最终结论]` 评分锚点。每点记录 `p_full`、`p_blocked`、Token 偏移和 KL，沿真实间距积分，得到 `ccr_auc` 和 `ccr_mean`。同时保存四槽位 Token 起止索引、推理长度、可定位的推理槽位数和跨 Token 边界。默认含首尾共 11 个采样位置，`--measure-points slots` 按槽位测量，可指定 10–20 个等间距位置。
- Gemma 4 使用 `CCR-masked`。Eager 4D 掩码分别传给全局层和滑窗层。两类层的评分锚点及全部候选预测位置都屏蔽推理 Token。全局层保留完整 prompt，局部层保留原生窗口内的 prompt 边。纯文本加载提取 Gemma4 或 Gemma4 Unified 的文本骨干，复用原 checkpoint 的文本权重和生成停止符。 [Gemma 4 文档](https://huggingface.co/docs/transformers/model_doc/gemma4) · [Gemma 4 Unified 文档](https://huggingface.co/docs/transformers/model_doc/gemma4_unified)
- Qwen3.5 使用 `CCR-replay`。适配器核对配置与实际的全注意力、Gated DeltaNet、因果卷积模块。Blocked 从空缓存重放，用固定占位符替换实际推理 Token，并屏蔽其注意力键。两臂的序列长度、评分位置与绝对 RoPE 位置一致。重放保留 prompt 状态经过占位位置的中性递归和卷积推进，因此仍含位置与进度效应。每行记录 `blocked_pathways`、`residual_pathways` 与协议。两个协议单独运行和保存。
- `python -m legal_rl.analyze mechanism-summary --data INPUT --output SUMMARY` 汇总准确率、Macro-F1、格式覆盖率、有效 ECI/CCR 分母与并列率。中断的同协议贪心评测可使用 `--resume`。协议、模板或评分设置改变时使用新输出路径。

自检结果见 [CCR 通路隔离自检](archive/section3/reports/intervention_isolation.md)。复现可运行 `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m pytest -q -s tests/test_intervention_isolation.py`。

## SLJA 罪名预测

用以下命令把冻结的 SLJA 数据包转换为训练和评测 JSONL，并生成记录源文件及派生文件哈希的 `audit.json`。

```bash
python -m legal_rl.prepare_slja --source data/SLJA --output runs/slja-v1/data
```

训练和评测使用同一份四槽位提示。事实槽将「成立」映射为 `yes`，规范槽将「满足」映射为 `yes`。例外槽以是否存在需要保留的情形为判断对象，因此「保留」为 `yes`，「排除」为 `no`。材料不足时允许模型使用 `unknown`。评测视图使用 `fact` 作为 `text`，并保留题号、案件分组、罪名候选顺序及金标。

同题训练使用 `sft_dpo_aligned.jsonl`、`dpo.jsonl` 和 `grpo_sft_dpo_aligned.jsonl`，三者按同一顺序包含 2,980 题。转换检查三种负样本的数量、来源、结论和局部修改范围。源报告的长度放宽对按原始 `chosen` 长度的 15% 相对差标记，原始 pilot 状态保存在审计中。

Qwen3.5-4B 和 9B 可用同一个四卡入口手动启动。`--dry-run` 只打印命令，可放在子命令前预览。

```bash
python3 scripts/run_slja_qwen.py --dry-run run
python3 scripts/run_slja_qwen.py run
```

`run` 完成两款基座的四个划分后自动训练两款 SFT。训练期间写入每 rank 的损失与 Token 日志，并在 0%、25%、50%、100% 保存检查点和累计预算。训练退出后依次评估这些检查点。0% 复用已测基座，其他检查点在同一个锁定测试集上重测 ECI/CCR，并使用各自的探针集轨迹拟合探针。每个检查点的 `migration.jsonl` 保存逐题指标、Accuracy、Macro-F1 和四象限迁移，阈值沿用同款基座开发集。C/E/Q 与两类行为对照需要经核验的注释或案例对，进度文件 `pipeline.json` 记录这些项目的状态。

也可以单独运行阶段。

```bash
python3 scripts/run_slja_qwen.py measure all
python3 scripts/run_slja_qwen.py sft both
python3 scripts/run_slja_qwen.py evaluate-sft
```

`measure all` 依次测量 `dev`、`probe`、`train`、`test`，每款模型在两张卡上各跑一个分片。开发集完成后，脚本保存该模型的 CCR-AUC 中位数，再开放该输出目录的 `test` 测量。相同命令可续跑。`sft both` 使用 GPU 0、1 训练 4B，GPU 2、3 训练 9B，每个模型 1,490 个优化步，覆盖同一份 2,980 题的对齐 SFT 集。`sft 4b` 或 `sft 9b` 用四卡训练一个模型，共 745 步。两类命令都占用四张卡，请依次执行。

默认输入为 `runs/slja-v1/data`。产物写入 `runs/slja-qwen` 下的 `mechanism/`、`sft/` 和 `evaluation/`。测量中断可重跑原命令续接分片，训练结束后的评估中断可用同一输出目录的 `evaluate-sft` 继续。可在子命令前用 `--data`、`--output` 或 `--gpus` 指定其他路径或设备。SFT 短跑可用 `--output runs/slja-qwen-smoke sft both --steps 2`，独立保存产物。

## LexEval 四选一法律问答

在实验 Python 环境中生成修订视图，再从仓库根目录预览或启动四卡流程。

```bash
python -m legal_rl.prepare_lexeval --source data/LexEval --output runs/lexeval-v1/data
bash scripts/run_lexeval_qwen.sh --dry-run run
bash scripts/run_lexeval_qwen.sh --gpus 0,1,2,3 run
```

数据准备保留题干和原 A–D 选项顺序，转换四槽位 SFT 轨迹，并将同一法条题干的变体归为同组。按测试集、开发集、探针集、训练集的顺序保留跨集题组。两款 tokenizer 都按 4,096 Token 验证长度，基座评测预留 512 Token。按正确答案位置从合格训练题补齐缺额，得到 800 道测试题、500 道开发题、400 道探针题、3,883 道训练池题和 3,636 条对齐 SFT 轨迹。数据目录的 `audit.json` 记录源文件哈希、剔除及替换题号和长度检查结果。

启动脚本复用 SLJA 的四卡流程。两款 Qwen 各用两张卡完成基座全量测量，再各进行 1,818 个 SFT 优化步。按 0%、25%、50%、100% 保存预算和检查点，并使用固定探针集和测试集完成评测。结果写入 `runs/lexeval-qwen/`。也可单独执行 `measure all`、`sft both` 或 `evaluate-sft`。

LexEval 的 `run` 每 30 秒检查 `runs/slja-qwen/pipeline.json`。阶段为 `complete` 且指定的四张卡均空闲时，会自动启动 LexEval。在 tmux 中可以提前执行，省略参数也会进入同一监控流程。`--dry-run` 直接显示命令，独立子命令按原方式执行。SLJA 中断时，监控等到 SLJA 续跑完成再启动。

## SFT、DPO、GRPO

```bash
python -m legal_rl.post_train --config configs/training/sft.yaml \
  --model MODEL --data data/sft.jsonl --output runs/sft
python -m legal_rl.post_train --config configs/training/dpo.yaml \
  --model MODEL --data data/dpo.jsonl --output runs/dpo
python -m legal_rl.post_train --config configs/training/grpo.yaml \
  --model MODEL --data data/grpo.jsonl --output runs/grpo
```

使用 Gemma 4 训练时传入对应模型配置，载入该模型的 BF16、梯度检查点和长度预设。

```bash
python -m legal_rl.post_train --config configs/training/grpo.yaml \
  --model-config configs/models/gemma4_12b.yaml --model /path/to/gemma-4-12B-it \
  --data data/grpo.jsonl --output runs/gemma4-12b-grpo
```

两份 Gemma 4 配置的 GRPO 微批次均为每卡 1 条轨迹。生成、参考评分、策略评分和反传按微批次执行，优势和损失归一化使用完整采样组。E4B 的上下文和生成上限预设为 2048 / 256 Token，12B 为 1536 / 192 Token。CLI 可通过 `--grpo-micro-batch-size`、`--max-new-tokens`、`--max-seq-length` 覆盖预设。

单卡可直接运行或使用 `configs/training/accelerate_single.yaml`。多卡配置使用数据并行，每卡持有一份模型。

```bash
accelerate launch --config_file configs/training/accelerate_multi.yaml --num_processes 2 \
  -m legal_rl.post_train --config configs/training/sft.yaml \
  --model MODEL --data data/sft.jsonl --output runs/sft-ddp
```

- 默认超参在 `configs/training/common.yaml`。默认 LoRA，`--finetune full` 切换全量微调。`--device cpu --mixed-precision no` 用于小规模 CPU 验证。
- DPO 的 `beta` 和 `reference_model` 写在方法配置中。LoRA 且 reference 为空时，训练时禁用 adapter 复用基座。全量微调时载入独立冻结 reference。
- GRPO 每个采样组计算标准化优势，使用一次在线策略梯度更新。可配置 group size、温度、格式权重、结果权重和参考 KL 权重。默认 verifier 解析输出，独立记录合法标签、结构合规和正确性。可用 `module:Class` 替换，接口见 [LegalVerifier](legal_rl/verifiers/legal_verifier.py)。每个 rank 的日志记录每组奖励、优势和有效比例。
- 检查点是 `checkpoint-000`、`checkpoint-025`、`checkpoint-050`、`checkpoint-100`，进度按成功的优化器更新计数并向上取整。0% 清单引用未修改基座。每个检查点和运行目录均有 `budget.json`。样本数统计实际抽取次数，优化 Token 数统计进入损失的后缀 Token，跨 rank 求和。GPU 时间取最慢 rank 的训练窗口耗时，显存取最高 rank 的 PyTorch 峰值分配量。CPU 的两个 GPU 字段为 null。

```bash
python -m legal_rl.rollouts --checkpoint runs/sft/checkpoint-100 \
  --mechanism --temperature 0 --device cuda:0 --data data/test.jsonl --output runs/sft/checkpoint-100-eval.jsonl

python -m legal_rl.analyze checkpoint --base-dev BASE_DEV --base BASE_TEST \
  --data runs/sft/checkpoint-100-eval.jsonl --milestone 100 \
  --training-budget runs/sft/checkpoint-100/budget.json --output runs/sft/migration.jsonl
```

比较时固定候选表、选择温度、进度采样和干预协议。每个任务的 CCR-AUC 阈值使用基座开发集的中位数。高组要求严格超过阈值。

## 目录

| 路径 | 内容 |
| --- | --- |
| `legal_rl/`、`configs/` | 当前评测、模型适配和训练代码与配置 |
| `data/` | 当前 JSONL Schema 和合成数据 |
| `scripts/`、`tests/` | 当前 CPU 冒烟和测试 |
| `runs/` | 本地冻结逐题测量、原始曲线、历史检查点及运行产物 |
| [archive/section3/](archive/section3/README.md) | 旧计划、章节稿、中间图表、阶段报告和分析数据快照 |
| [archive/legacy/](archive/legacy/README.md) | 旧实验数据、结果、图表、基线和专项脚本 |

MAP-GRPO 和行为实验命令见 [实验说明](docs/map_grpo.md)。
