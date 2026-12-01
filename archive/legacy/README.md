# 历史实验归档

| 路径 | 内容 |
| --- | --- |
| `legal_reasoning_100/` | A–G 原始法律评测样本、清单和抽样记录，仅在本地归档 |
| [BENCHMARK_CONVERSION_REPORT.md](BENCHMARK_CONVERSION_REPORT.md) | A–G 转换报告 |
| [baseline/](baseline/README.md) | LawBench 基线代码和划分清单，样本与运行产物保存在本地 |
| `MD/` 和 `graphs/` | 历史 ECI、CCR、C/E/Q 分析和制图数据，仅在本地归档 |
| `runs/` | Stage 1/2、Bench300、早期 ECI/CCR 和其他本地运行结果 |
| [scripts/](scripts/) | 旧实验批处理和分析入口 |
| [examples/](examples/) | 首版输入样例 |
| [configs/models/](configs/models/) | 原 Llama 3.1 和 3.2 对照配置 |

`runs/phases_cpu_smoke/` 是调整合成样例前的首次 CPU 冒烟记录。通过验收的结果位于仓库根目录的 `runs/phases_cpu_smoke_verified/`、`runs/phases_cpu_full_dpo/` 和 `runs/phases_cpu_ddp_sft/`。这些运行的检查点清单引用现有基座路径。

历史日志、JSONL 和检查点文件保留运行当时的内容，内部记录的路径和指标名反映当时的环境。旧的根目录 `runs/<历史实验>` 对应此处的 `runs/<历史实验>`。正式训练数据格式和当前入口见 [项目 README](../../README.md)。

从仓库根目录可以用 `python -m archive.legacy.scripts.<脚本名> --help` 查看历史脚本入口。复现实验可使用归档下 `runs/reproduction/` 作为新输出位置。续跑历史批次前复制所需运行目录，保留原始结果供核对。
