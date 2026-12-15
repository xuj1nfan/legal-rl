# Qwen3.5 SFT、DPO、GRPO 实验覆盖对照

| 项目 | 三份汇总对照 |
| --- | --- |
| 基座测量 | 共同使用 SLJA、LexEval 和 Qwen3.5-4B、9B。四个模型与数据集组合各含 dev、probe、train、test，共 16 组。 |
| 正式训练 | 每种方法各四次完整训练。三种方法有配置、逐阶段预算和 Loss。DPO 另有偏好对构成，GRPO 另有奖励分项和同奖组统计。 |
| 锁定测试集 | 三种方法均覆盖 0%、25%、50%、100%，每组 800 题。Accuracy、Macro-F1、格式合规、ECI、CCR、四象限和同题迁移都已有结果。 |
| 锁定探针集 | 三种方法现各有 16 组。DPO 复用四组共用基座和两组已核验的 4B 最终检查点，GRPO 复用四组共用基座。其余 22 组已用原检查点和同一批 400 道题补跑生成与线性探针。 |
| Token 长度 | SFT 有历史 SLJA 预检。为 DPO 和 GRPO 补表时，对两个数据集按各方法实际训练输入及配置重新分词，统计最小值、P95 和最大值。 |
| 先导与短跑 | SFT 汇总另含早期基座测量、短程 SFT 和检查点重载记录。正式训练和检查点评估已覆盖三方法流程。 |
| 行为实验 | 局部 C/E/Q 已完成历史测量和新口径重打分，共 1,029 条有效记录。跨检查点同题结果在 33 个有效配对处收口。输入层 3.4.1 留作后续研究。 [最终离线汇总](../../../qwen35_section3_supplement_summary/FINAL_OFFLINE_RESULTS.md) |

[SFT 汇总](../../../qwen35_sft_experiment_summary/README.md) · [DPO 汇总](../../../qwen35_dpo_experiment_summary/README.md) · [GRPO 汇总](../../../qwen35_grpo_experiment_summary/README.md) · [三方法测试集同题对照](../../../qwen35_grpo_experiment_summary/tables/sft_dpo_grpo_test_comparison.csv)

DPO 的最长训练输入为 3,119 Token。GRPO 的最长 prompt 加单条生成预算为 3,439 Token，均在各自 4,096 Token 的配置上限内。 [DPO 长度预检](../../../qwen35_dpo_experiment_summary/tables/training_token_preflight.csv) · [GRPO 长度预检](../../../qwen35_grpo_experiment_summary/tables/training_token_preflight.csv)

## 探针结果的读法

所有补测使用温度 0、最多 512 个新 Token、种子 42。新生成使用 Transformers 批量贪心推理。选层沿用 SFT 的按题组划分、约 25% 验证份额，取 exception 节点验证准确率最高的层，并列时取最早层。四个节点的最终拟合使用该检查点全部符合条件的轨迹。训练池金标给出类别先验。

从四个 SFT 最终检查点各按 prompt 长度抽查 12 题，用批量推理重跑。和已有的逐题生成相比，最终标签一致 47/48，完整文本一致 13/48。补测的探针结果应结合这个实现差异解读。 [SLJA 4B 抽查](../../../runs/qwen-probe-backfill/parity-slja-4b.json) · [SLJA 9B 抽查](../../../runs/qwen-probe-backfill/parity-slja-9b.json) · [LexEval 4B 抽查](../../../runs/qwen-probe-backfill/parity-lexeval-4b.json) · [LexEval 9B 抽查](../../../runs/qwen-probe-backfill/parity-lexeval-9b.json)

探针集 Accuracy 和 Macro-F1 使用全体 400 题、金标和严格解析。选层验证准确率使用有效轨迹的验证子集和模型生成标签。同一检查点应同时看正确题数、拟合覆盖和选层验证分母。训练后 probe 检查点按 SFT 口径收集生成与拟合结果。ECI 和 CCR 的检查点比较来自锁定测试集。

[三方法探针同题对照](../../../qwen35_grpo_experiment_summary/tables/sft_dpo_grpo_probe_comparison.csv) · [DPO 逐题拟合状态](../../../qwen35_dpo_experiment_summary/details/probe_questions.csv.gz) · [GRPO 逐题拟合状态](../../../qwen35_grpo_experiment_summary/details/probe_questions.csv.gz)

## 最终检查点的探针结果

每格依次列出严格答对题数、纳入拟合题数和选层验证答对数。

| 数据集 | 模型 | SFT | DPO | GRPO |
| --- | --- | --- | --- | --- |
| SLJA | 4B | 395/400 · 400/400 · 100/100 | 386/400 · 392/400 · 97/98 | 394/400 · 399/400 · 100/100 |
| SLJA | 9B | 394/400 · 400/400 · 100/100 | 388/400 · 32/400 · 8/8 | 393/400 · 399/400 · 100/100 |
| LexEval | 4B | 331/400 · 399/400 · 90/100 | 137/400 · 157/400 · 35/39 | 334/400 · 397/400 · 66/99 |
| LexEval | 9B | 343/400 · 400/400 · 95/100 | 325/400 · 6/400 · 1/2 | 339/400 · 400/400 · 91/100 |

DPO 9B 的两个最终检查点分别有 367 道 SLJA 题和 389 道 LexEval 题因槽位缺失、重复或顺序异常被排除。它们的选层验证分别只有 8 题和 2 题。 [DPO 拟合覆盖与排除原因](../../../qwen35_dpo_experiment_summary/tables/probe_fits.csv)

LexEval 测试集对照的 `final_accuracy` 对三种方法应用相同的结论选项恢复规则。严格 Accuracy、Macro-F1 和机制指标各用原评估口径。 [LexEval 答案恢复统计](../../../qwen35_grpo_experiment_summary/tables/lexeval_answer_recovery.csv)

原 DPO 来源索引中的 `legal_rl/post_train.py` 和 `scripts/run_qwen_dpo.py` 是旧代码快照的哈希，当前工作区版本已有变更。补测数据、权重和逐题产物的哈希记录在新增来源表。 [DPO 补测来源](../../../qwen35_dpo_experiment_summary/tables/probe_sources.csv) · [GRPO 补测来源](../../../qwen35_grpo_experiment_summary/tables/probe_sources.csv)
