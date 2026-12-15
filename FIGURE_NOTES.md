# 第 3 节代表性图表（6 张）

**数据来源**：`xjf@10.24.30.133:/home/xjf/projects/legal-rl-ceq/paper_analysis_data/qwen35_section3_supplement_summary/tables/`
**生成脚本**：`make_figures.py`（matplotlib + pandas，读取本目录下的 `qwen35_section3_supplement_summary/tables/*.csv`）
**输出**：`figures/fig1–fig6`（PNG 300 dpi + 矢量 PDF），`figures/figures_pack.pdf` 为六图合集
**配套数值表**：绝对 Accuracy/Macro-F1 及 95% CI、p01/p10、E/Q 分拆、四象限迁移、分位数见 [deliverables/DATA_CLOSURE.md](deliverables/DATA_CLOSURE.md)
**固定口径**：每任务 800 道锁定测试题；40 组（2 任务 × 2 规模 × [{基座}, SFT/DPO/GRPO × 25/50/100%]）；CCR 有效 31,036 条，槽位有效 29,403 条。图中坐标轴与图例为英文，如需中文版可改脚本中的标签常量后重跑。

| 图 | 文件 | 对应问题 | 主要证据 |
|---|---|---|---|
| 1 | `fig1_mechanism_trajectories` | 后训练改变了哪些机制量 | ECI、CCR-AUC、CCR-mean、推理长度随检查点变化 |
| 2 | `fig2_ccr_process_curves` | 依赖在推理过程的什么位置累积 | 位置级 KL 曲线 $d(t)$（基座 vs 三种终点） |
| 3 | `fig3_slot_localization` | 依赖集中在哪个推理槽位 | CCR-AUC 的事实/规范/例外三槽位分解 |
| 4 | `fig4_behavior_ceq` | 机制变化有没有行为含义 | 正确轨迹脆弱性 $C_{\rm ctrl}$、净标签翻转率 $Q_{\rm net}$ |
| 5 | `fig5_quadrant_composition` | 样本在 ECI×CCR 象限中如何分布 | 各检查点的当前象限构成 |
| 6 | `fig6_accuracy_decomposition` | 准确率增益来自早期还是后续 | $\Delta{\rm Acc}_{\rm final}=\Delta{\rm Acc}_0+\Delta D$ 及 95% 区间 |

---

## 图 1　后训练过程中的机制轨迹

**建议题注**：后训练过程中的机制轨迹。四列依次为 SLJA-4B、SLJA-9B、LexEval-4B、LexEval-9B；四行依次为早期承诺指数（ECI）率、全过程因果依赖面积（CCR-AUC）、单位长度平均依赖（CCR-mean）和推理长度。横轴为按预算归一化的训练进度（0/25/50/100%），黑色方块为基座。空心点表示 LexEval-4B DPO 终点只有 339/800 题具有有效 CCR。

**读图要点**

- SFT 与 GRPO 都把"最终答案在推理开始前已居首"的比例大幅推高：SLJA-4B 的 ECI 由 0.481 升至 0.837（SFT，配对差 +35.6 pp，95% CI [31.6, 39.7]）和 0.757（GRPO，+27.9 pp [24.1, 31.7]）；LexEval-9B 的 SFT +7.2 pp [4.2, 10.3]。LexEval-4B 的 ECI 基本不动（0.37→0.39），说明该任务上的准确率提升不是靠早期标签排序。
- 依赖方向分化：SFT 让 CCR-AUC 由 15.0 升到 46.4（SLJA-4B）、由 19.7 升到 45.1（LexEval-9B）；GRPO 反而降到 9.6 和 17.0（SLJA-4B 配对差 −5.4 nat·token [−7.1, −3.7]）。
- 长度是面积变化的直接来源之一：SFT 的推理长度由 92 增至 195 tokens（+102.3 [100.1, 104.6]），GRPO 基本不变（−2.5 [−3.5, −1.6]）。因此 CCR-mean 行用于区分"变长"与"单位长度依赖增强"：SFT 的 CCR-mean 仍由 0.157 升到 0.240。
- DPO 的轨迹不稳定（SLJA-4B 的 ECI 在 50% 检查点跌到 0.36 后回升），LexEval-4B DPO 的 CCR 只覆盖可解析子集，不能与其余点直接比较。

**数据**：`section3_main_metrics.csv` 的 `eci_rate`、`ccr_auc_mean`、`ccr_mean_mean`、`reasoning_tokens_mean`；配对区间取自 `paired_statistics.csv`（`comparison=base`，5,000 次案件级 bootstrap）。

---

## 图 2　推理过程中的位置级分布差异

**建议题注**：沿推理轨迹的位置级因果分布差异。纵轴为同一轨迹在 Full 与 Blocked 两种读出下的平均 KL 散度 $d(t)$，横轴为相对推理位置 $t/L$。黑线为基座，彩色线为各方法 100% 检查点。$d(0)=0$ 由构造保证（空前缀下两种读出相同）。曲线由实测节点就近归入 0.0–1.0 的十分位后取题均值。

**读图要点**

- 基座的依赖在末段才抬升（SLJA-4B 在 0.8–0.9 处约 0.29–0.33），随后在终点位置回落；GRPO 在 0.7 之前保持在 0.07 以下，0.8 之后才升到 0.31。
- SFT 在 SLJA 两个规模上于 0.6 附近出现明显峰值（0.79 / 0.37），说明其阻断敏感度主要集中在规范匹配—例外审查的衔接处；LexEval 上没有同样的尖峰，曲线整体抬升。
- LexEval-4B DPO 在 0.1–0.9 区间维持在 0.65–1.0（可解析子集 n=339），是"解析失败与高依赖读数同时出现"的典型，应与图 1 的空心点、图 6(c) 的 DPO 负增益一起读。

**数据**：`section3_gold_curve.csv`（`progress_bucket`、`mean_kl`、`mean_full_gold`、`mean_blocked_gold`）。

---

## 图 3　CCR-AUC 的槽位构成

**建议题注**：CCR-AUC 在三个结构化推理槽位上的构成。条内百分比为槽位面积占该题组总 CCR-AUC 的份额，条上方数字为**具备可识别槽位边界的子集**上的总 CCR-AUC（nat·token），红框与红字标注槽位覆盖率低于 50% 的组及其槽位有效题数；四个条依次为基座、SFT、DPO、GRPO 的 100% 检查点。

**读图要点**

- 基座在 SLJA-4B 的依赖以例外/抗辩审查为主（56%），SFT 后重心移到规范匹配（26%→51%，例外降到 33%）；总 AUC 同时由 15.0 升到 46.4。
- GRPO 不仅总量低，构成也几乎不变（例外 66% / 规范 15%），说明它没有重建槽位级的依赖结构。
- LexEval 基座的例外槽位份额为 49–56%，SFT 后降到 35–45%、规范匹配份额上升；LexEval-4B DPO 的总量 160.5 来自解析失败子集，只作诊断参考。

**与图 1 的口径核对。** 图 1 的 CCR-AUC 取全部 CCR 有效题，图 3 的槽位面积只能取"模板完整、槽位边界可识别"的题；DPO 终点在这两个口径上的分母差别很大，因而数值不同，但两者都正确：

| 组 | 图 1 CCR-AUC（n） | 图 3 槽位面积和（n） | 槽位覆盖率 |
|---|---:|---:|---:|
| SLJA-9B DPO 100% | 27.49（787） | 19.14（52） | 6.5% |
| LexEval-9B DPO 100% | 78.54（690） | 99.55（10） | 1.3% |
| LexEval-4B DPO 100% | 159.79（339） | 160.50（334） | 41.8% |

出现差异的原因是 DPO 终点大量轨迹模板破损（SLJA-9B 745/800、LexEval-9B 779/800、LexEval-4B 58/800 条模板异常），能识别出三段槽位的只是少数"干净"轨迹，选择偏差使其平均依赖与全体 CCR 有效题不同。其余终点组的槽位覆盖率均 ≥97%；除 SLJA-4B DPO 100%（98.2%，差 0.35）外，槽位面积和与图 1 的 CCR-AUC 差异小于 0.001。终稿引用时应把图 3 的柱顶数字读作"槽位有效子集的总面积"，不要与图 1 的组均值直接相减。

**数据**：`section3_slot_direction.csv` 的 `area_nat_token_mean`（`slot` ∈ facts / rule / exception）；`section3_main_metrics.csv` 的 `slot_n` / `slot_coverage` 提供各组有效题数。三槽位面积之和在槽位覆盖完整的组上等于 `ccr_auc_mean`。

---

## 图 4　局部判断翻转的行为响应

**建议题注**：局部推理判断翻转的行为响应。左图为正确轨迹脆弱性 $C_{\rm ctrl}$（原本答对且目标判断正确的题，把正确判断改错后金标评分下降的幅度），右图为净标签翻转率 $Q_{\rm net}=Q_{\rm flip}-Q_{\rm ctrl}$。点为组内均值，`n=` 为该条件的有效样本量；有效配对数少于 5 的点不绘制，"n/a"表示该条件没有有效分母。

**读图要点**

- 基座的正确轨迹脆弱性在 LexEval-4B 最高（0.684），SLJA-4B 次之（0.339）；SFT 后分别降到 0.314 和 0.045，GRPO 为 0.186 和 0.138。即训练后"改错一个中间判断"更难撼动原有正确答案。
- 标签翻转率同步下降：SLJA-4B 的 $Q_{\rm net}$ 由 0.317 降到 0.053（SFT）、0.032（GRPO）；LexEval-4B 由 0.393 降到 0.100（SFT），GRPO 为 −0.036（翻转臂的标签变化率低于同义改写臂）。
- 这些条件组来自分别抽样的历史检查点，不是同题配对，且 $S_0$ 总量很小（33 个有效配对中仅 3 个），故未绘 $E_{\rm ctrl}$：其取值集中在 0.9–1.0（最低 0.62），且分母过小，信息量低。该图应作为阶段性行为证据报告。

**数据**：`section3_ceq_final_rescored.csv` 的 `C_ctrl`、`E_ctrl`、`Q_net`、`s1`、`s0`（基座 `milestone=0`，方法 `milestone=100`）。

---

## 图 5　ECI × CCR 四象限构成

**建议题注**：各检查点的 ECI × CCR 四象限构成。每个面板为一项任务×规模，四条自左至右为基座、SFT、DPO、GRPO 的 100% 检查点；颜色为按该任务/规模基座开发集阈值划分的当前象限：Discovery（ECI 0、CCR 高）、Formal-justification（ECI 1、CCR 高）、Justification（ECI 1、CCR 低）、Bypass（ECI 0、CCR 低）。每 800 题中约 22 题无法分类，不计入分母。

**读图要点**

- SFT 把样本大规模推入 Formal-justification：SLJA-4B 由 17% 升到 73%，SLJA-9B 由 29% 升到 64%，Bypass 由 22%/15% 降到 0.5%/0%。LexEval 上 SFT 更多进入 Discovery（35%→60%、36%→62%），因为该任务的 ECI 上限本身较低。
- GRPO 在 SLJA-4B 主要进入 Justification（31%→54%），即"早期已定、显式依赖低"；LexEval-9B 的 Bypass 反而升到 44%。
- DPO 的迁移方向不一致：SLJA-4B 的 Justification 略升（31%→39%），LexEval-4B 的 Discovery 由 35% 升到 58%，与图 1 中 DPO 的 CCR 高位、准确率下降相互印证。

**数据**：`metrics.csv` 中 `grouping=current` 的 `n`（四象限计数），`milestone ∈ {0,100}`。条件迁移率（origin→destination）另见 `quadrant_migrations.csv`。

---

## 图 6　准确率变化的早期/后续分解

**建议题注**：相对基座的严格准确率变化分解。蓝色条为早期答案分量 $\Delta{\rm Acc}_0$，橙色条为早期到最终的净变化 $\Delta D$，黑色菱形为总变化 $\Delta{\rm Acc}_{\rm final}$ 及 5,000 次案件配对 bootstrap 的 95% 区间；三者满足 $\Delta{\rm Acc}_{\rm final}=\Delta{\rm Acc}_0+\Delta D$。每格分母为 800 道对齐题。

**读图要点**

- SLJA-4B 的增益几乎全部来自早期：SFT 早期 +40.1 pp、后续 −35.8 pp，净 +4.4 pp [2.75, 6.12]；GRPO 为 +32.4 / −27.5 / +4.9 [3.38, 6.50]。早期已经答对的题变多，可再"由错改对"的空间随之收缩，因此负的 $\Delta D$ 不应读作推理能力退化。
- SLJA-9B 三项变化都很小（净 +2.0 / +0.1 / +1.5 pp），SFT 与 GRPO 的早期分量接近 0，说明该规模上增益与早期排序关系不大。
- LexEval-9B 的 GRPO 是反例：早期仅 +1.0 pp，后续 +13.0 pp，净 +14.0 pp [11.3, 16.8]，增益主要来自推理过程；SFT 则是 +9.3 / +4.8 / +14.0，两分量各贡献一部分。
- LexEval-4B DPO 的 −37.8 pp 主要由严格解析失败造成（终点严格准确率 37.0%，恢复口径 77.6%），不宜作为机制结论。

**数据**：`section3_accuracy_decomposition.csv`（`Acc_0`、`Acc_final`、`delta_Acc_0`、`delta_D_k`、`delta_Acc_final` 及其 `ci_low`/`ci_high`）。

---

## 通用说明与限制

1. **口径**：准确率为严格标签解析；CCR-AUC 按真实 token 偏移梯形积分（nat·token）；CCR-mean 先逐题除以推理长度再取均值（nat/token）；$\tau=1.5$；ECI 为最终标签在 $t=0$ 是否居首。
2. **LexEval-4B DPO**：终点 461/800 题严格解析失败，CCR 仅 339 题有效，槽位 334 题。图 1 用空心点、图 3 用红框与 n 标注、图 6(c) 用条内标注提示，该组数值不应与其余组直接横向比较。
3. **小样本行为指标**：C/E/Q 覆盖 1,029 条重打分记录，条件分母 1–41 不等，且各检查点分别抽样；同题配对仅 33 个（$S_1$=30、$S_0$=3）。图 4 已抑制 n<5 的点并标注分母。
4. **长度混淆**：CCR-AUC 随推理长度增长，图 1 同时给出 CCR-mean 与长度；跨任务比较时应以槽位进度或 CCR-mean 为主。图 3 的面积和与图 1 的 CCR-AUC 只在高槽位覆盖率时可视为同一口径。
5. **过程曲线**：图 2 的十分位桶由实测节点就近归入，桶内取题均值，因而存在锯齿；未做平滑处理。
6. **未作图的计划内容**："准确率—法律条件响应"关系图（`rethinking.md` 7.3 第 5 项）所需决定性条件变化与无关扰动数据尚未产出（`section3.md` 3.4.1 留作后续），本组六图不含该维度。
7. **区间**：只有图 6 画了 95% bootstrap 区间（案件级重抽 5,000 次）；图 1 的配对差区间在 `paired_statistics.csv` 中可查，图 2/3/4/5 为点估计。
8. **复现**：在本目录运行 `python make_figures.py`；脚本仅依赖 pandas / numpy / matplotlib，并按文件名读取 `qwen35_section3_supplement_summary/tables`。
