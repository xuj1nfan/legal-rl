# Phase 0 核查与对齐

工作区中的修订稿位于 [rethinking.md](../rethinking.md)。未找到名为 `Rethinking_Post_Training_Legal_Reasoning_Revised.md` 的文件。核查覆盖 `legal_rl/`、`baseline/`、`scripts/`、`tests/` 的代码，依赖文件、README、样例和数据清单。图表、运行目录以及采样结果属于历史产物。

| 结论 | 核查位置（修改前行号） | 对齐处理 |
| --- | --- | --- |
| 一致 | `legal_rl/process_metrics.py:62 early_metrics`、`:119 measure` | rollout 使用实际生成的最终合法标签，在原 prompt 末尾计算二值 ECI、排名、margin、概率与并列标志。保留同一分母规则，并补充完整 P0 分布。 |
| 一致但缺失 | `legal_rl/process_metrics.py:17 candidate_tokens`、`:29 candidate_scores`、`:102 integrate`、`:145 trajectory` | 已使用固定 verbalizer、Token 对数概率求和、CCR 温度 1.5、真实 Token 间距和梯形积分。补齐每点完整 Full/Blocked 分布、长度归一化和协议元数据。 |
| 冲突 | `legal_rl/mechanism.py:11 early_commitment`、`:17 early_commitment_new`；`legal_rl/diagnose.py:199 diagnose_row` | 探针轨迹原来输出早晚比值和先验以上的连续分数。统一由 rollout 提供主 ECI，探针提供各节点置信度和瓶颈。 |
| 冲突 | `legal_rl/diagnose.py:42 ccr_kl`、`:63 ccr`、`:90 ccr_labels`、`:250 main`；`legal_rl/prepare.py:15 prepare_rows`；`legal_rl/analyze.py:209 main` | 原默认指标为终点 Top-K 并集 KL（温度 3.0），另一个终点在候选集计算。象限入口原来读取通用 CCR 和连续 ECI 阈值 0.8。主指标统一使用 ECI 与 CCR-AUC。旧全词表终点以 `ccr_endpoint_legacy` 显式导出。 |
| 过时 | `scripts/run_new_ccr_experiment.py:20`、`:56`；`scripts/run_ccr_y_ablation.py:19 worker`；`scripts/resume_bench300_with_ceq.py:24 run_config` | 原批处理入口改用全过程测量，旧候选集消融入口改为读取显式终点对照。续跑入口校验当前协议版本，防止新测量混入旧分片。 |
| 缺失 | `legal_rl/common.py:73 prompt`、`:118 structured_slots`、`:141 parse`；`legal_rl/intervene.py:9 intervene_row`、`:40 verified_flip`；`legal_rl/mechanism.py:41 branch_prefix` | 已有离散状态和槽位解析，使用英文标记。新 prompt 使用中文标准四槽位，复用统一解析与干预定位，兼容历史英文响应。 |
| 部分一致 | `legal_rl/diagnose.py:154 fit_probes`、`:221 oof_diagnose`；`legal_rl/analyze.py:46 checkpoint_comparison`；`baseline/data.py:48 main`；`legal_rl/alignment.py:66 main`；`legal_rl/convert_benchmarks.py:137 convert` | 内外层探针已按题目分组，检查点已有开发集与测试集重叠检查。LawBench 旧划分每源题一行且 ID 互异。补齐标准数据的题目/案件 ID 分组及四划分检查，探针和对齐入口使用同一分组键。 |
| 缺失 | `legal_rl/rollouts.py:61 main`；`requirements.txt:2` | 主评测只支持 eager Qwen3。训练依赖范围排除了原生 Qwen3.5 所需版本。Phase 1 引入按实际计算图检查的适配器。 |
| 缺失 | `legal_rl/train.py:70 main`；`baseline/train.py:17 main` | 两条入口均为 GRPO 系列实验。Phase 2 增加统一 SFT、DPO、GRPO、进度检查点与预算记录。 |

## 核验结果

- 检查现有 LawBench 训练和测试文件，共 2,000 条训练记录、500 条测试记录，题号未跨集。新划分测试覆盖同题多轨迹及同案多题。
- `diagnose` 保留探针置信度与瓶颈功能。主指标从 `rollouts --mechanism` 产生，已有终点字段不参与象限。
- [架构隔离报告](intervention_isolation.md) 和 [数据 Schema](../../../data/README_SCHEMA.md) 给出新入口的复现与数据约束。历史运行目录和图表保持原口径。
