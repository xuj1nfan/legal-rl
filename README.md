# 法律推理机制测量与后训练

研究协议见 [修订研究计划](rethinking.md)，代码与计划的逐项核对见 [Phase 0 核查](reports/phase0_audit.md)。数据字段与示例见 [JSONL Schema](data/README_SCHEMA.md)。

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
- 候选 verbalizer 为一个空格加原始标签，各候选固定 Token 序列的对数概率求和，候选 Token 序列存在前缀包含时全体追加 EOS。默认温度为 1.5。候选编码长度不等时提示，通过 `--length-norm` 运行敏感性分析。
- CCR 在真实推理前缀后追加固定 `[最终结论]` 评分锚点。每点记录 `p_full`、`p_blocked`、Token 偏移和 KL，沿真实间距积分，得到 `ccr_auc` 和 `ccr_mean`。同时保存四槽位 Token 起止索引、推理长度、可定位的推理槽位数和跨 Token 边界。默认含首尾共 11 个采样位置，`--measure-points slots` 按槽位测量，可指定 10–20 个等间距位置。
- Gemma 4 使用 `CCR-masked`。Eager 4D 掩码分别传给全局层和滑窗层。两类层的评分锚点及全部候选预测位置都屏蔽推理 Token。全局层保留完整 prompt，局部层保留原生窗口内的 prompt 边。纯文本加载提取 Gemma4 或 Gemma4 Unified 的文本骨干，复用原 checkpoint 的文本权重和生成停止符。 [Gemma 4 文档](https://huggingface.co/docs/transformers/model_doc/gemma4) · [Gemma 4 Unified 文档](https://huggingface.co/docs/transformers/model_doc/gemma4_unified)
- Qwen3.5 使用 `CCR-replay`。适配器核对配置与实际的全注意力、Gated DeltaNet、因果卷积模块。Blocked 从空缓存重放，用固定占位符替换实际推理 Token，并屏蔽其注意力键。两臂的序列长度、评分位置与绝对 RoPE 位置一致。重放保留 prompt 状态经过占位位置的中性递归和卷积推进，因此仍含位置与进度效应。每行记录 `blocked_pathways`、`residual_pathways` 与协议。两个协议单独运行和保存。
- `python -m legal_rl.analyze mechanism-summary --data INPUT --output SUMMARY` 汇总准确率、Macro-F1、格式覆盖率、有效 ECI/CCR 分母与并列率。中断的同协议贪心评测可使用 `--resume`。协议、模板或评分设置改变时使用新输出路径。

自检结果见 [CCR 通路隔离自检](reports/intervention_isolation.md)。复现可运行 `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m pytest -q -s tests/test_intervention_isolation.py`。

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
| `reports/` | Phase 0 核查和隔离自检报告 |
| `runs/` | 当前运行产物，保留了通过验收的 CPU 结果 |
| [archive/legacy/](archive/legacy/README.md) | 旧实验数据、结果、图表、基线和专项脚本 |

MAP-GRPO 和行为实验命令见 [实验说明](docs/map_grpo.md)。
