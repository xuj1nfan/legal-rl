"""Summarize P1.1 scored cells using paired case bootstrap and render figures."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.run_p06_p08_analysis import REPS, SEED, CaseBootstrap
from scripts.run_p09_eci_ccr_joint import stats
from scripts.run_p11_cross_prefix import METHODS, OUTPUT, REGIMES, TASKS, digest

P09 = OUTPUT.parents[1] / "research-p0/p09_eci_ccr_joint/question_level_results.csv"
P08 = P09.parent.parent / "p06_p08/question_level_results.csv"
METRICS = ("ccr_mean","ccr_auc","endpoint_kl","delta_gold_mean","delta_gold_end","start_correct",
           "end_correct","anchored_top1_same","anchored_end_in_start_top_set","reasoning_tokens")
CELLS = tuple(product(METHODS,repeat=2))


def historical_questions(path=None):
    source = path or (P09 if P09.is_file() else P08)
    table = pd.read_csv(source,low_memory=False)
    if "I" not in table:
        table["I"] = table.anchored_strict_initial_correct
    if "F" not in table:
        table["F"] = table.correct
    return table,source


def linear_contrasts():
    d = {}
    for m in METHODS:
        d[f"receiver_on_{m}"] = {(m,"sft"):1,(m,"grpo"):-1}
        d[f"source_on_{m}"] = {("sft",m):1,("grpo",m):-1}
    d["receiver_avg_sg"] = {k: v/2 for m in ("sft","grpo") for k,v in d[f"receiver_on_{m}"].items()}
    d["source_avg_sg"] = {k: v/2 for m in ("sft","grpo") for k,v in d[f"source_on_{m}"].items()}
    d["interaction"] = {("sft","sft"):1,("sft","grpo"):-1,("grpo","sft"):-1,("grpo","grpo"):1}
    d["diagonal"] = {("sft","sft"):1,("grpo","grpo"):-1}
    return d


def cache_rows(root, scope, n, allow_partial):
    cells, audit, coverage = [], {}, []
    for dataset,size in TASKS:
        path=root/scope/f"n{n}"/f"{dataset}-{size}"
        manifests={}
        for receiver in METHODS:
            source=path/receiver/"manifest.json"
            if source.exists():
                manifests[receiver]=json.loads(source.read_text())
        if not manifests:
            if not allow_partial:
                raise ValueError(f"{path}: no scores")
            continue
        ids=next(iter(manifests.values()))["question_ids"]
        coverage.append(dict(dataset=dataset,model_size=size,selected_n=len(ids)))
        for receiver in METHODS:
            manifest=manifests.get(receiver)
            if manifest and manifest["question_ids"] != ids:
                raise ValueError(f"{path}: receiver samples differ")
            for q in ids:
                file=path/receiver/f"{digest(q)}.json"
                tag=dict(dataset=dataset,model_size=size,question_id=q,receiver=receiver)
                if not file.is_file():
                    if not allow_partial:
                        raise ValueError(f"Missing score file: {file}")
                    cells.extend(dict(**tag,regime=regime,source=source,status="not_scored")
                                 for regime,source in product(REGIMES,METHODS))
                    continue
                result=json.loads(file.read_text())
                assert result["question_id"]==q and result["classifier_manifest"]==digest(manifest)
                assert {(r["regime"],r["source"]) for r in result["cells"]}==set(product(REGIMES,METHODS))
                for row in result["cells"]:
                    assert row["receiver"]==receiver and row["question_id"]==q
                    cells.append(dict(dataset=dataset,model_size=size,**row,elapsed_seconds=result["elapsed_seconds"],
                                      peak_reserved_mib=result.get("peak_reserved_mib"),
                                      peak_allocated_mib=result.get("peak_allocated_mib")))
                for m,a in result["audits"].items():
                    entry=dict(dataset=dataset,model_size=size,**a)
                    assert audit.setdefault((dataset,size,q,m),entry)==entry
    return pd.DataFrame(cells),pd.DataFrame(audit.values()),coverage


def contrast_values(matrix, weights):
    return sum(coef*matrix[cell].to_numpy() for cell,coef in weights.items())


def export_tables(cells,audit,p09,n):
    tables=defaultdict(list)
    contrasts=linear_contrasts()
    for (dataset,size), group in cells.groupby(["dataset","model_size"]):
        tag=dict(dataset=dataset,model_size=size)
        base=p09.query("method == 'base'").loc[p09.dataset.eq(dataset)&p09.model_size.eq(size)].set_index("question_id")
        ids=pd.Index(sorted(group.question_id.unique()))
        base=base.reindex(ids)
        assert base.case_id.notna().all() and len(ids)==n
        boot=CaseBootstrap(base.case_id.to_numpy(),REPS,SEED)
        boot.weights=np.asfortranarray(boot.weights)
        a=audit.loc[audit.dataset.eq(dataset)&audit.model_size.eq(size)]
        clean=~ids.isin(a.loc[a.explicit_answer_cue.eq(True),"question_id"]) if not a.empty and "explicit_answer_cue" in a else np.ones(len(ids),bool)
        full_matrices={}
        valid_by_regime={}
        scopes={"all":np.ones(len(ids),bool),"no_explicit_answer_cue":clean}
        for v in (0,1):
            scopes[f"base_initial_{v}"]=base.I.eq(v).to_numpy()
            scopes[f"base_eci_{v}"]=base.anchored_strict_eci.eq(v).to_numpy()
        for name in ("Q1","Q2","Q3","Q4","Missing"):
            scopes[f"base_{name}"]=base.anchored_strict_group.eq(name).to_numpy()
        for regime, sheet in group.groupby("regime"):
            pivot=lambda field: sheet.pivot(index="question_id",columns=["source","receiver"],values=field).reindex(index=ids,columns=pd.MultiIndex.from_tuples(CELLS))
            complete=pivot("status").eq("ok").all(axis=1).to_numpy()
            valid_by_regime[regime]=complete
            for status,count in sheet.status.value_counts().items():
                tables["coverage"].append(dict(**tag,regime=regime,status=status,cells_n=count,
                                               expected_cells_n=n*9,common_questions_n=int(complete.sum()),
                                               selected_n=n))
            for metric in METRICS:
                if metric not in sheet:
                    continue
                matrix=pivot(metric).astype(float)
                full_matrices[regime,metric]=matrix
                for cell in CELLS:
                    x=matrix[cell].to_numpy()
                    available=np.isfinite(x)
                    tables["matrix"].append(dict(**tag,regime=regime,metric=metric,source=cell[0],receiver=cell[1],
                                                 n=int(complete.sum()), available_n=int(available.sum()),
                                                 **stats(boot,{"estimate":x},complete)))
                for scope,eligible in scopes.items():
                    if scope!="all" and metric not in ("ccr_mean","delta_gold_mean","end_correct"):
                        continue
                    common=complete & eligible
                    for label,w in contrasts.items():
                        values=contrast_values(matrix,w)
                        if scope=="all" and metric=="ccr_mean":
                            for q,value,included in zip(ids,values,common):
                                tables["question_effects"].append(dict(**tag,question_id=q,case_id=base.case_id.loc[q],
                                                                       regime=regime,contrast=label,
                                                                       delta=value,all_nine_available=included))
                        for support,mask in (("all_nine",common),("contrast_available",eligible&np.isfinite(values))):
                            if support=="contrast_available" and scope!="all":
                                continue
                            tables["effects"].append(dict(
                                **tag,regime=regime,metric=metric,scope=scope,support=support,contrast=label,
                                n=int(mask.sum()),selected_n=int(eligible.sum()),cases=base.case_id[mask].nunique(),
                                **stats(boot,{"estimate":values},mask)))
                if complete.any():
                    lhs=contrast_values(matrix,contrasts["diagonal"])[complete]
                    rhs=sum(contrast_values(matrix,contrasts[key])[complete] for key in ("receiver_avg_sg","source_avg_sg"))
                    assert np.allclose(lhs,rhs,atol=1e-12,rtol=0)
        for regime in ("first64","answer_anchor"):
            if "full" not in valid_by_regime or regime not in valid_by_regime:
                continue
            common=valid_by_regime[regime]&valid_by_regime["full"]
            for metric in METRICS:
                if (regime,metric) not in full_matrices:
                    continue
                main=full_matrices["full",metric]
                alternate=full_matrices[regime,metric]
                for label,w in contrasts.items():
                    x,y=contrast_values(main,w),contrast_values(alternate,w)
                    tables["sensitivity"].append(dict(**tag,regime=regime,metric=metric,contrast=label,
                        n=int(common.sum()),cases=base.case_id[common].nunique(),selected_n=n,
                        **stats(boot,{"full_matched":x,"alternate":y,"alternate_minus_full":y-x},common)))
        for regime in REGIMES:
            sheet=group.loc[group.regime.eq(regime)&group.status.eq("ok")]
            full=group.loc[group.regime.eq("full")&group.status.eq("ok")]
            if sheet.empty or full.empty:
                continue
            paired=sheet.merge(full,on=["question_id","source","receiver"],suffixes=("","_original"))
            for (s,r),z in paired.groupby(["source","receiver"]):
                values=z.set_index("question_id").reindex(ids)
                valid=values.start_label.notna()&values.start_label_original.notna()
                changed=values.start_label.ne(values.start_label_original).astype(int)
                tables["start_label_sensitivity"].append(dict(**tag,regime=regime,source=s,receiver=r,n=int(valid.sum()),
                    **stats(boot,{"change_rate":changed},valid.to_numpy())))
    return {k:pd.DataFrame(v) for k,v in tables.items()}


def figures(tables,dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix=tables["matrix"].query("metric=='ccr_mean'")
    effects=tables["effects"].query("metric=='ccr_mean' and scope=='all' and support=='all_nine'")
    fig,axes=plt.subplots(3,4,figsize=(11.6,8),layout="constrained")
    peak=matrix.estimate.max()
    peak=float(peak) if np.isfinite(peak) and peak>0 else 1.
    for i,regime in enumerate(REGIMES):
        for j,(dataset,size) in enumerate(TASKS):
            ax=axes[i,j]
            m=matrix.loc[matrix.dataset.eq(dataset)&matrix.model_size.eq(size)&matrix.regime.eq(regime)]
            values=m.set_index(["source","receiver"]).estimate.reindex(pd.MultiIndex.from_tuples(CELLS)).to_numpy().reshape(3,3)
            image=ax.imshow(values,cmap="viridis",vmin=0,vmax=peak)
            for y,x in product(range(3),repeat=2):
                val=values[y,x]
                ax.text(x,y,f"{val:.3f}" if np.isfinite(val) else "NA",ha="center",va="center",
                        color="black" if val>peak*.55 else "white")
            ax.set_xticks(range(3),[m.upper() for m in METHODS],fontsize=8)
            if j==0:
                ax.set_yticks(range(3),[m.upper() for m in METHODS],fontsize=8)
            else:
                ax.set_yticks([])
            ax.set_title(f"{dataset.upper()} {size.upper()}  n={int(m.n.max()) if len(m) else 0}",fontsize=10)
            if j==0:
                ax.set_ylabel(regime.replace("_"," ").title()+"\nPrefix source")
            if i==2:
                ax.set_xlabel("Receiver")
    fig.colorbar(image,ax=axes.ravel().tolist(),label="CCR-mean")
    for suffix in ("png","pdf"):
        fig.savefig(dest/f"Fig1_matrix.{suffix}",dpi=320)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11.6,5),sharey=True,layout="constrained")
    show=[("receiver_avg_sg","Receiver SFT − GRPO"),("source_avg_sg","Source SFT − GRPO"),
          ("interaction","Source × receiver interaction")]
    for ax,(contrast,title) in zip(axes,show):
        for i,(dataset,size) in enumerate(TASKS):
            for j,(regime,color) in enumerate(zip(REGIMES,("#007E87","#A54819","#6460A4"))):
                r=effects[effects.dataset.eq(dataset)&effects.model_size.eq(size)&effects.regime.eq(regime)&effects.contrast.eq(contrast)]
                if r.empty or not np.isfinite(r.iloc[0].estimate):
                    continue
                r=r.iloc[0]
                y=i+(j-1)*.19
                ax.plot([r.estimate_lo,r.estimate_hi],[y,y],color=color)
                ax.plot(r.estimate,y,"o",color=color,label=regime if i==0 else None)
        ax.set_yticks(range(4),[f"{d.upper()} {s.upper()}" for d,s in TASKS])
        ax.axvline(0,color=".35",lw=.65)
        ax.set_title(title,fontsize=10)
        ax.set_xlabel("CCR-mean difference")
        ax.grid(axis="x",alpha=.2)
    axes[0].invert_yaxis()
    if axes[-1].get_legend_handles_labels()[0]:
        axes[-1].legend(frameon=False)
    for suffix in ("png","pdf"):
        fig.savefig(dest/f"Fig2_effects.{suffix}",dpi=320)
    plt.close(fig)


def format_effect(row, key="estimate"):
    point, low, high = (row.get(key,np.nan),row.get(f"{key}_lo",np.nan),row.get(f"{key}_hi",np.nan))
    if not np.isfinite(point):
        return "NA"
    if not (np.isfinite(low) and np.isfinite(high)):
        return f"{point:+.4f} [NA]"
    return f"{point:+.4f} [{low:+.4f}, {high:+.4f}]"


def scientific_report(dest,tables,scope,partial):
    effects=tables["effects"].query("metric=='ccr_mean' and scope=='all' and support=='all_nine'")
    report=[
        "# P1.1　固定推理前缀的交叉重评分",
        "",
        "本报告使用探索性法律样本。每个配置在评分前固定按题号哈希排序的题集。行是原推理文本来源，列是接收权重，采用同题、同提示与同候选的配对比较。历史严格生成 ECI 只用于 Base 分层。交叉评分的首尾标签一致性另存为 anchored_top1_same，并另报终点首选属于起点并列最高集合的比例。",
        "",
        "每个估计使用 5,000 次案件级配对 bootstrap 的 95% 百分位区间。主表要求同题九个单元格都可评分。附表提供各对照可用题集、逐题差、不同分母以及 Base 起点、ECI 和四象限切片。样本小于 5 案只报点估计。各配置及切片区间用于描述本批历史权重和来源文本。",
        "",
        "## 完整前缀、固定长度与替代锚点",
        "",
        "接收差是分别固定 SFT 和 GRPO 文本时的接收权重差，再取其等权平均。来源差是分别固定 SFT 和 GRPO 权重时的文本来源差，再取其等权平均。二者逐题之和等于 SFT 对角线减 GRPO 对角线。交互项为 SFT 文本上的接收差减 GRPO 文本上的接收差。正斜率或正交互刻画分布敏感性；金标方向和终点准确率见独立统计列。",
        "",
        "| 配置 | 口径 | 九格共同题数 | 接收差 | 来源差 | 交互 | 对角线差 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    focus=["receiver_avg_sg","source_avg_sg","interaction","diagonal"]
    regimes={"full":"完整文本","first64":"前 64 词元","answer_anchor":"[答案] 锚点"}
    for dataset,size in TASKS:
        for regime in REGIMES:
            data=effects.loc[effects.dataset.eq(dataset)&effects.model_size.eq(size)&effects.regime.eq(regime)].set_index("contrast")
            if data.empty:
                continue
            entries=" | ".join(format_effect(data.loc[k]) for k in focus)
            report.append(f"| {dataset.upper()} {size.upper()} | {regimes[regime]} | {int(data.n.iloc[0])} | {entries} |")
    report.extend(["","[逐题效应](question_effects.csv) · [固定行与列全部对照](effects.csv) · "
                   "[交叉矩阵](Fig1_matrix.pdf) · [效应区间](Fig2_effects.pdf)","",
                   "## 稳健性与核验",""])
    for regime in ("first64","answer_anchor"):
        sensitivity=tables["sensitivity"].query("metric=='ccr_mean' and regime==@regime and contrast in @focus")
        for row in sensitivity.to_dict("records"):
            if row["contrast"]=="diagonal":
                continue
            clean={"receiver_avg_sg":"接收差","source_avg_sg":"来源差","interaction":"交互"}[row["contrast"]]
            report.append(f"- {row['dataset'].upper()} {row['model_size'].upper()}，{regimes[regime]}的{clean}与同题完整文本相比改变 "
                          f"{format_effect(row,'alternate_minus_full')}（{row['n']} 题）。")
    diag=tables["diagonal_audit"]
    checked=diag.query("status=='within_tolerance'")
    maximum=lambda field: float(checked[field].max()) if not checked.empty else float("nan")
    report.extend(["",f"在 {len(checked)} 个可对照的完整前缀对角线中，最大节点概率绝对差为 "
                   f"{maximum('max_probability_error'):.6g}，最大节点 KL 差为 {maximum('max_kl_error'):.6g}，"
                   f"最大 CCR-mean 差为 {maximum('ccr_mean_error'):.6g}。历史曲线缺失单列。",
                   "",
                   "[对角线审计](diagonal_audit.csv) · [样本与缺失](coverage.csv) · [同题长度及锚点复核](sensitivity.csv) · "
                   "[起点首选变化](start_label_sensitivity.csv) · [推理文本审计](prefix_audit.csv)",
                   "",
                   "## 和 P0.9 的关系",
                   "",
                   "同文接收差与固定接收权重的文本来源差分别对应 P0.9 留下的两条解释。固定长度分析把同一批题的完整轨迹和 64 词元前缀重评分放在共同支持集上。前缀截断也改变可用内容与位置窗口，效应仍须结合支持方向以及结束标签解释。若同文接收差在完整和等长设置同向，下一步可用等长关键真／关键假与无关真／无关假区分更善用真信息与更易被假信息带偏。若差异主要集中在来源行或交互中，可先检验同题不同文本提供了什么信息、以及接收模型是否依赖书写结构。训练权重、文本来源和自然生成得分相关，本实验不识别训练方法对端到端准确率的因果效应。",
                   ""])
    if partial or scope!="formal":
        report.insert(2,"**当前输出为部分数据或冒烟结果，暂不用于回答研究问题。**")
    (dest/"REPORT.md").write_text("\n".join(report),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=OUTPUT)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--questions",type=int,default=128)
    parser.add_argument("--allow-partial",action="store_true")
    parser.add_argument("--historical-question-table",type=Path,help="P0.9 or P0.6–P0.8 question-level CSV")
    parser.add_argument("--scope",choices=("smoke_native","formal"),default="formal")
    args=parser.parse_args()
    dest=args.output or args.input/f"analysis_{args.scope}_n{args.questions}"
    if dest.exists():
        parser.error(f"Output exists: {dest}")
    with threadpool_limits(limits=1):
        cells,audit,_=cache_rows(args.input,args.scope,args.questions,args.allow_partial)
        if cells.empty or not cells.status.eq("ok").any():
            raise ValueError("No scored cells available")
        dest.mkdir(parents=True,exist_ok=False)
        p09,history_path=historical_questions(args.historical_question_table)
        print(f"Historical question strata: {history_path}",flush=True)
        fields=["dataset","model_size","question_id","method","anchored_strict_eci",
                "anchored_strict_group","I","F","ccr_mean"]
        source_history=p09.loc[p09.method.eq("base")|p09.milestone.eq(100),fields].rename(columns={
            "method":"source","anchored_strict_eci":"source_historical_strict_eci",
            "anchored_strict_group":"source_historical_quadrant","I":"source_historical_initial_correct",
            "F":"source_historical_strict_correct","ccr_mean":"source_historical_ccr_mean"})
        cells=cells.merge(source_history,on=["dataset","model_size","question_id","source"],how="left",validate="many_to_one")
        tables=export_tables(cells,audit,p09,args.questions)
        tables["question_level"]=cells.drop(columns="curve",errors="ignore")
        tables["diagonal_audit"]=pd.json_normalize(
            [dict(dataset=r.dataset,model_size=r.model_size,question_id=r.question_id,receiver=r.receiver,**r.diagonal)
             for r in cells.itertuples() if isinstance(getattr(r,"diagonal",None),dict)])
        tables["prefix_audit"]=audit
        for name,table in tables.items():
            table.to_csv(dest/f"{name}.csv",index=False,na_rep="NA")
        figures(tables,dest)
        scientific_report(dest,tables,args.scope,args.allow_partial)


if __name__=="__main__":
    main()
