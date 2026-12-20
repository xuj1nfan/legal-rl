# P1.1　固定推理前缀的交叉重评分

**交接状态。** 四组预抽样和文本审计完成。LexEval 4B、9B 已各完成 1 道预抽题的三种口径与完整 3×3 冒烟，共 54 个评分单元。6 个完整前缀对角线的节点概率和 KL 均逐值复现。SLJA 两个规模的原始评分器完整矩阵冒烟和四组正式评分待续跑。原服务器的等待队列已停止，交接时没有正式缓存。

## 固定样本与可用前缀

按题号的 SHA-256 哈希预抽每组 128 题，哈希输入固定为种子串 `20261215` 和题号。哈希顺序不使用训练后表现，两种规模使用相同题号时抽到同一批题。每组入选题对应 128 个独立案件。

| 配置 | 入选题 | 三种来源均有完整前缀 | 三种来源均达到 64 词元 | 历史对角线可对照数，Base / SFT / GRPO |
| --- | ---: | ---: | ---: | --- |
| SLJA 4B | 128 | 128 | 128 | 128 / 127 / 127 |
| SLJA 9B | 128 | 128 | 128 | 128 / 127 / 127 |
| LexEval 4B | 128 | 126 | 117 | 124 / 128 / 126 |
| LexEval 9B | 128 | 128 | 122 | 121 / 128 / 128 |

LexEval 4B 有 2 条 GRPO 输出缺少最终结论标记，按原题保留缺失。所有纳入的 1,534 条前缀均找到了三段理由和可对齐的结论边界。历史严格生成标签非法时，只要既有推理文本完整，仍可前向重评分。此类题没有对应历史曲线可做对角线复现。自动规则标出 3 条显式金标提示候选，均来自 LexEval SFT。主实验保留原文，敏感性分析按题剔除命中项。规则覆盖显式表述，隐含的答案信息需要通过受控内容实验区分。[哈希样本](preflight_n128/sample_manifest.csv)

## 对角线与显存放行

原始评分器先在 LexEval 两个规模上各做了 Base、SFT、GRPO 的独立自然生成对角线抽查，6 组 Full/Blocked 节点概率与 CCR-mean 逐值复现，显存峰值为 8,266–18,716 MiB。后续对预抽题 `lexeval:2_2:233` 完成两个规模各 27 个单元的联合冒烟。6 个完整前缀对角线的最大概率差和 KL 差均为 0，CCR-mean 最大绝对差约为 5.6×10⁻¹⁷。联合冒烟的显存峰值为 8,750–17,994 MiB，按 PyTorch reserved 口径报告。

一次跨上下文打包验证在 SLJA 4B 上得到最大节点概率差 0.0606，超过预设 0.012 容差。用单上下文历史评分器立即重查同一题，最大概率差恢复为 0。正式实现沿用历史候选批处理和原始 CCR-replay，复用同题、同锚点、同位置的重复起点评分及中性阻断评分。所有有历史曲线的正式对角线继续逐题核对，超出容差时停止该计算。[联合冒烟统计](smoke_summary.csv)

## 正式估计如何回答研究问题

- 固定同一推理文本，对比 SFT 与 GRPO 接收权重。固定同一接收权重，对比 SFT 与 GRPO 文本来源。交互为两个来源上的接收差之差。
- 主口径为完整前缀 CCR-mean。前 64 词元采用三段都达到该长度的固定题集，完整曲线同时在该题集复算；替代锚点统一使用 `[答案]` 重新读取首尾和全过程。金标支持差和终点标签随 CCR 一起报告。
- 五千次案件级配对 bootstrap 复用同一题的全部可用单元格。主表采用九格共同有效题，另报对照专属分母，以及 P0.9 的 Base 起点、严格生成 ECI 和四象限分层。交叉读出的首尾一致性有独立字段。
- 完整结果按固定文本与固定权重拆解 P0.9 自然生成差。即使同文差或交互得到支持，真假关键内容是否分别产生收益和代价，仍由后续受控干预验证。

## 在另一台服务器续跑

### 准备固定输入与环境

在新服务器同步 GitHub 上的提交，然后进入仓库根目录。GitHub 交接包含代码、测试、抽样清单、冒烟摘要和输入校验清单。原始法律逐题轨迹与模型权重经已有的服务器间存储渠道迁移。

- [仓库相对路径校验清单](repo_inputs.sha256) 列出 12 个原始测试 JSONL、8 个 LoRA 配置与 8 个 LoRA 权重文件。把它们放回仓库相对路径。若将 12 个 JSONL 另放在带 `runs/` 子目录的冻结归档根下，评分时使用 `--archive /path/to/archive-root`。LoRA 另存时，用 `--checkpoint-root /path/to/checkpoint-root`，该目录也应包含相同的 `runs/` 相对结构。
- [基座文件校验清单](base_model_files.sha256) 对应模型根目录下的 `Qwen3.5-4B/` 与 `Qwen3.5-9B/`。使用原检查点的完整模型目录，保留索引、分词器、聊天模板和分片。将目录位置传给 `--model-root`。
- GPU 冒烟使用 Python 3.11、PyTorch 2.6.0+cu124、Transformers 5.24.1、PEFT 0.22.0、Accelerate 1.15.0、Tokenizers 0.23.3 和 huggingface-hub 2.5.0。优先复用同版本运行时及原生 PyTorch CCR-replay 路径。本机未安装 `flash-linear-attention` 和 `causal-conv1d` 加速核。CPU 统计环境另需 NumPy、pandas、SciPy、scikit-learn、Matplotlib 和 threadpoolctl。切换 GPU 架构或算子时，先对照冒烟的数值审计。

可用下列命令校验。将示例路径替换为新服务器上的实际位置。

```bash
P11_HANDOFF=runs/research-p1/p11_cross_prefix
P11_REPO="$(pwd)"
P11_MODELS=/path/to/models
P11_PYTHON=/path/to/scoring-env/bin/python
P11_STATS_PYTHON=/path/to/statistics-env/bin/python
P11_OUT="$P11_REPO/$P11_HANDOFF/resume"
sha256sum -c "$P11_HANDOFF/repo_inputs.sha256"
(cd "$P11_MODELS" && sha256sum -c "$P11_REPO/$P11_HANDOFF/base_model_files.sha256")
nvidia-smi --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv
```

如果原主机的 28 个仓库相对文件尚未迁移，可在新仓库根目录执行下面的拉取命令。请替换源主机和仓库路径。基座权重从可访问的模型存储另行复制。

```bash
awk '{print $2}' "$P11_HANDOFF/repo_inputs.sha256" > /tmp/legal-rl-p11-input-paths.txt
rsync -av --files-from=/tmp/legal-rl-p11-input-paths.txt USER@OLD_HOST:/path/to/legal-rl/ ./
```

### 重新核验冒烟，再跑正式评分

评分器要求 `CUDA_VISIBLE_DEVICES` 指定一张空闲 GPU 的 UUID。下列命令中的选项固定使用 128 题抽样与独立输出目录。若已准备同版本运行时覆盖目录，可在执行评分命令前把该目录加入 `PYTHONPATH`。

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
P11_COMMON=(--output "$P11_OUT" --model-root "$P11_MODELS" --questions 128)
CUDA_VISIBLE_DEVICES='' "$P11_PYTHON" -m scripts.run_p11_cross_prefix "${P11_COMMON[@]}" --prepare
diff -u "$P11_HANDOFF/preflight_n128/sample_manifest.csv"   "$P11_OUT/preflight_n128/sample_manifest.csv"

P11_GPU=GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
CUDA_VISIBLE_DEVICES="$P11_GPU" "$P11_PYTHON" -m scripts.run_p11_cross_prefix   "${P11_COMMON[@]}" --smoke 1
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 "$P11_STATS_PYTHON" -m scripts.analyze_p11_cross_prefix   --input "$P11_OUT" --scope smoke_native --allow-partial
```

先查看 `analysis_smoke_native_n128/diagonal_audit.csv`。四个配置各有三个完整前缀对角线，节点概率、节点 KL 与 CCR-mean 的绝对容差分别为 0.012、0.10、0.012。超出容差时评分脚本会重查原始路径并报错，应先核对输入、权重、分词器和算子版本。GPU 显存峰值见冒烟的 `question_level.csv` 中 `peak_reserved_mib` 字段。

```bash
CUDA_VISIBLE_DEVICES="$P11_GPU" "$P11_PYTHON" -m scripts.run_p11_cross_prefix "${P11_COMMON[@]}"
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 "$P11_STATS_PYTHON" -m scripts.analyze_p11_cross_prefix   --input "$P11_OUT" --questions 128
```

- 一个输出目录支持按 `--dataset`、`--size`、`--receiver` 分开运行。同一组合可继续按 `--shards N --shard K` 分片，`K` 从 0 到 `N−1`。例如两张空闲卡各运行一片，除了卡 UUID 和 `--shard 0/1` 外，保持 `--shards 2` 和共同参数一致。同一服务器使用同一个输出目录，文件锁协调分片。
- `formal/n128/` 内按配置、接收模型和题号保存带完整曲线的 JSON。中断后以同样设置重跑，脚本会复用完整写入的题目。缓存检查运行时版本、输入路径、文件大小和修改时间。跨机路径变化时，先用新的输出目录完成冒烟；本次交接没有正式缓存需要迁移。
- 主统计会检查四组和三种接收权重的缓存是否齐全。结果保存在 `analysis_formal_n128/`，其中包含中文报告、CSV 与两组 PDF/PNG 图。统计会优先读取本地 P0.9 逐题表。新服务器只有 GitHub 追踪的 P0.6–P0.8 逐题表时，会自动回退到这份冻结分层输入；可用 `--historical-question-table` 显式指定。
- 扩展到 800 题时，将评分和分析的 `--questions` 都设为 800。128 题按同一哈希顺序包含在全量样本内。全量输出另存为 `n800`，现有实现会重新评分其中重叠的题目。
