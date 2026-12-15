# 第 3 节历史归档

这里保存第 3 节原实验阶段的计划、稿件和交付物。后续工作以仓库根目录的 [最终研究计划](../../real_plan.md) 为准。P0 的本地数据路径和复现入口见 [冻结数据清单](../../FINAL_DATA_INVENTORY.md)。

| 内容 | 入口 |
| --- | --- |
| 历史计划与章节稿 | [早期研究计划](rethinking.md) · [第 3 节稿](section3.md) |
| 中间图表和表格 | [图表说明](FIGURE_NOTES.md) · [图表文件](figures/) · [表格统计说明](deliverables/DATA_CLOSURE.md) · [表格文件](deliverables/) |
| 阶段报告 | [Phase 0 核查](reports/phase0_audit.md) · [通路隔离自检](reports/intervention_isolation.md) · [实验覆盖](reports/qwen35_experiment_coverage.md) |
| 冻结分析数据快照 | [数据快照入口](paper_analysis_data/README.md) · [SHA-256 清单](paper_analysis_data/SHA256SUMS) |

快照保留原文件内容和内部目录结构。Git 忽略其中的大型 `runs/` 数据，完整快照见当前工作区。运行 `sha256sum -c SHA256SUMS` 时，从快照目录执行。
