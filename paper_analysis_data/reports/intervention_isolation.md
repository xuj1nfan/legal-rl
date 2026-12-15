# CCR 通路隔离自检

环境为 CPU、FP32、Transformers 5.24.1 和 PyTorch 2.6。使用原生微型 Gemma4、Gemma4 Unified 和 Qwen3.5 随机权重模型。每个架构随机替换 5 次推理段，每次保持两条样本的 7 个推理 Token、序列长度和位置一致，比较锚点末尾与两个已给定候选 Token 对应的评分 logits。另改动原 prompt，以确认 Blocked 条件下 prompt 仍能影响答案分布。

| 架构与协议 | Blocked 推理扰动最大绝对误差 | Full 推理扰动最大绝对变化 | Blocked 原 prompt 扰动最大绝对变化 |
| --- | ---: | ---: | ---: |
| Gemma4（E4B 文本架构，含共享 KV） · CCR-masked | 0.0 | 0.52913511 | 0.40741622 |
| Gemma4 Unified（12B 文本架构） · CCR-masked | 0.0 | 0.40887091 | 0.38329172 |
| Qwen3.5 · CCR-replay | 0.0 | 0.03267036 | 0.03016900 |

Gemma 4 全局层使用因果掩码，滑窗层进一步与原生窗口取交集。两种掩码从第一个评分锚点位置起屏蔽推理键。全局层可访问完整 prompt，局部层保留其窗口内的 prompt 键。空干预时的 logits 与原生掩码逐项相同。两个微型条件生成 checkpoint 都能载入对应的纯文本类，并得到一致的 logits 和贪心生成结果。 [E4B 官方配置](https://huggingface.co/google/gemma-4-E4B-it/raw/main/config.json) · [12B 官方配置](https://huggingface.co/google/gemma-4-12B-it/raw/main/config.json)

使用本地 E4B、12B 和 Qwen3.5-4B 的 tokenizer 文件确认 `enable_thinking=False` 生效。E4B 直接结束于模型轮次起始标记，12B 和 Qwen3.5-4B 保留各自的空思考通道。

Qwen3.5 4B 本地配置与 9B 官方配置均有 24 层线性注意力和 8 层全注意力。加载后检查每层实际 mixer 及卷积模块。自检使用 Gated DeltaNet 和因果卷积的原生 CPU 前向。Blocked 以相同物理长度和绝对位置从空缓存执行重放，在推理区放入固定占位符并屏蔽对应的全注意力键。由真实推理内容写入的卷积和递归状态不进入重放。原 prompt 状态仍经过中性位置推进，且绝对位置包含进度信息。结果使用 `CCR-replay`。另用微型多模态 checkpoint 验证了 `AutoModelForCausalLM` 载入后文本权重逐张量一致。 [Qwen3.5-9B 官方配置](https://huggingface.co/Qwen/Qwen3.5-9B/raw/main/config.json)

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m pytest -q -s tests/test_intervention_isolation.py
```

## 正式权重与 CUDA 复验

本地 Qwen3.5-4B 正式权重已通过 CPU / FP32 通路复验。使用实际 tokenizer、38 个推理 Token、4 个评分 query 和 5 次随机扰动。Blocked 推理扰动最大绝对误差为 `0.0`，Full 推理扰动最大绝对变化为 `10.17375469`，Blocked 原 prompt 扰动最大绝对变化为 `10.92874241`。 原始 JSON 保存在本地 `runs/gpu-validation-20261201/qwen35-4b-isolation-cpu.json`。

在空闲 GPU 上可复现正式权重隔离测试及三种方法的 CUDA 冒烟。将设备编号与模型路径替换为本机对应值。

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.check_intervention \
  --model-config configs/models/qwen35-4b.yaml --model /path/to/Qwen3.5-4B \
  --output runs/cuda-validation/qwen35-4b-isolation.json

CUDA_VISIBLE_DEVICES=0 SMOKE_DEVICE=cuda PYTHON_BIN=python \
  bash scripts/smoke_test_train_and_eval.sh runs/cuda-validation/torch-smoke
```

同一隔离入口可使用其余三份模型 YAML。CUDA 结果和训练实测以运行报告为准。

正式 Gemma 4 权重和 CUDA 训练显存尚待验收。本轮验证使用 CPU 和本地微型 checkpoint。

CPU 训练验收使用微型 Gemma4 条件生成 checkpoint。SFT、DPO、GRPO 各训练两步，重新加载四个里程碑并验收 96 条 ECI / CCR 记录。GRPO 逐条生成和反传，并在两个 CPU 进程下额外验证了梯度同步与预算汇总。全套 pytest 为 51 项通过，另有两个加载子测试通过。
