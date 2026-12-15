# P0 CPU 分析

逐题核对了 40 组、32,000 条记录，其中 31,036 条有首尾曲线。区间使用 5,000 次案件级配对 bootstrap。

## P0.1–P0.2 评分审计和分解

严格生成准确率以全部题目为分母。比较两种起点时固定 Base 与对照检查点都有曲线的题。统一起终点读出使用首尾的 Full 分布及冻结候选顺序。严格标签缺失时 ECI 记为缺失。LexEval 恢复只接受结论首行的合法句首选项，CCR 仍按原覆盖率报告。

| 基座 | 首尾曲线有效题 | 原起点答对 | 统一起点答对 |
| --- | ---: | ---: | ---: |
| slja 4b | 795 | 345 | 768 |
| slja 9b | 798 | 480 | 780 |
| lexeval 4b | 778 | 236 | 587 |
| lexeval 9b | 732 | 184 | 551 |

## P0.3 CCR 增量检验

基座合法错题用来估计修复，基座正确题用来估计丢失，非法输出单列。SFT 与 GRPO 终点参与比较，每个类别至少覆盖 10 个案件才进入五折。负的样本外误差差值代表加入指标后误差下降。区间基于固定折叠的样本外预测和案件重抽。

统一起点下，4 个可拟合配置中有 0 个的 CCR-mean 相对终点 KL 的对数损失变化区间全小于零。脚本报告逐配置结果，跨配置结论需要结合一致性与 Brier 分数判断。

## P0.4 两法选择的可行性

| 任务 | 规模 | SFT − GRPO（pp） | 95% 区间（pp） |
| --- | --- | ---: | ---: |
| slja | 4b | -0.500 | [-1.375, +0.250] |
| slja | 9b | +0.500 | [-0.375, +1.375] |
| lexeval | 4b | +3.000 | [+0.620, +5.388] |
| lexeval | 9b | +0.000 | [-2.133, +1.998] |

四个配置等权时，固定 SFT 相对事后逐配置选优损失 0.125 pp。

四个配置等权时，固定 GRPO 相对事后逐配置选优损失 0.875 pp。

事后选优使用同一批测试结果，给出当前配置上的潜在收益。若该收益小于各配置的抽样波动，扩展训练矩阵的依据较弱。现有区间覆盖题目抽样波动。独立种子和留出任务需要另行验证。

## 输出文件

- [p01_sources.csv](p01_sources.csv)
- [p01_scoring_audit.csv](p01_scoring_audit.csv)
- [p01_questions.csv](p01_questions.csv)
- [p01_parse_transitions.csv](p01_parse_transitions.csv)
- [p02_decomposition.csv](p02_decomposition.csv)
- [p02_group_contributions.csv](p02_group_contributions.csv)
- [p02_common_correct_ccr.csv](p02_common_correct_ccr.csv)
- [p03_incremental_metrics.csv](p03_incremental_metrics.csv)
- [p03_out_of_fold.csv](p03_out_of_fold.csv)
- [p04_method_comparison.csv](p04_method_comparison.csv)
- [p04_oracle_regret.csv](p04_oracle_regret.csv)
