# LawBench 标准 GRPO 基线

使用已安装根目录 `requirements.txt` 的 Python 环境，从项目根目录执行以下命令。本实现只覆盖 LawBench zero-shot 的 1-2、2-2、2-4、2-8、3-6 五个离散标签任务，沿用 `~/probe` 的原题提示和严格解析规则；无法解析的回答奖励为 0。没有使用 MAP 选题、结构化推理格式或 probe 的混合题筛选。其他开放任务未实现评分，不能将结果称为完整 LawBench 分数。

**数据限制**：这些文件本身是 LawBench 评测题。划分出的 test 仅是本实验的题目级留出集；训练已污染 LawBench，不能用该模型在完整原始 LawBench 上声称独立基准结果。不同任务可能存在内容重叠，划分未做跨任务去重。

```bash
baseline_root=archive/legacy/baseline
reproduction="$baseline_root/runs/reproduction"
python -m archive.legacy.baseline.data --output "$reproduction/data"
torchrun --standalone --nproc_per_node=4 -m archive.legacy.baseline.train --data "$reproduction/data/train.jsonl" --output "$reproduction/grpo"
python -m archive.legacy.baseline.evaluate --data "$reproduction/data/test.jsonl" --output "$reproduction/base_eval.jsonl"
python -m archive.legacy.baseline.evaluate --data "$reproduction/data/test.jsonl" --adapter "$reproduction/grpo" --output "$reproduction/grpo_eval.jsonl"
```

数据按任务、种子固定随机划分，默认 80%/20%；`manifest.json` 保存各任务数量及源文件哈希。训练每步均匀采样一道题，采样 8 个回答，二元奖励按组内样本标准差归一化；使用 token 级裁剪目标和相对初始模型的 KL 估计（默认系数 0.04），LoRA rank 16。采样温度 0.8，top-p 1；KL 也在同一温度下计算。超出生成长度的输出仍按实际文本解析。参数和逐组回答、奖励、损失分别保存在 `config.json`、`train.jsonl`，最终保存 adapter 和 tokenizer。输出目录必须为空；目前不支持断点续训。直接运行 `python -m archive.legacy.baseline.train` 为单卡；`torchrun` 启动四卡数据并行，每卡持有完整模型，每步各采样一组并平均梯度，即每步共处理四组（默认 32 个回答），因此与单卡同样步数的采样预算不同。四卡日志分别为 `train-rank0.jsonl` 至 `train-rank3.jsonl`，进度条只由 rank 0 输出；summary 的生成 token 和组数为所有卡之和。训练使用 SDPA 注意力和梯度检查点降低长题显存占用。显存和运行时间取决于模型及题目长度。

评估使用贪心解码，相同的严格解析器输出逐题结果和各任务准确率；解析失败计为错误并单独统计。这是自定义严格评分，不等同 LawBench 官方评分。运行前请确认 GPU 空闲；可用 `--help` 查看所有参数。短冒烟可设 `--steps 1 --group-size 2 --max-new-tokens 16`，训练结果不代表正式实验。
