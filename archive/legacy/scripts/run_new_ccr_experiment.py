import argparse, json, os, pickle, subprocess, sys
import csv, statistics
from scipy.stats import spearmanr
from pathlib import Path
from collections import Counter
from legal_rl.common import read_jsonl, write_jsonl, validate_structure
from legal_rl.prepare import prepare_rows

archive_runs = Path(__file__).resolve().parents[1] / 'runs'
parser = argparse.ArgumentParser()
parser.add_argument('--output', default=str(archive_runs / 'reproduction' / 'ccr_new'))
parser.add_argument('--ccr-threshold', type=float, required=True)
parser.add_argument('--model', default='/data/xujinfan/models/qwen3-4b-instruct')
a = parser.parse_args()
if not 0 <= a.ccr_threshold < float('inf'): parser.error('CCR threshold must be finite and nonnegative')
root=Path(a.output)
if root.exists(): parser.error(f'Output already exists: {root}')
s1=root/'stage1'; s2=root/'stage2'; (s2/'shards').mkdir(parents=True); s1.mkdir(parents=True)
model=a.model; py=sys.executable
(root/'config.json').write_text(json.dumps(dict(model=model, ccr_threshold=a.ccr_threshold, ccr_temperature=1.5, oof_folds=4), indent=2)+'\n')

def parallel(name, commands):
    print(name, flush=True); procs=[]
    for i,cmd in enumerate(commands):
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), OMP_NUM_THREADS='4', HF_HUB_OFFLINE='1')
        log=(root/f'{name}_{i}.log').open('w')
        procs.append((subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for p,log in procs: codes.append(p.wait()); log.close()
    print(name,'exit codes',codes,flush=True)
    if any(codes): raise SystemExit(f'{name} failed: {codes}')

inputs=[read_jsonl(archive_runs / 'stage1' / f'input_{i}.jsonl') for i in range(4)]
for i,rs in enumerate(inputs): write_jsonl(s1/f'input_{i}.jsonl',rs)
parallel('rollout',[[py,'-m','legal_rl.rollouts','--model',model,'--data',str(s1/f'input_{i}.jsonl'),'--output',str(s1/f'seed_{i}.jsonl'),'--samples','1','--temperature','0','--max-new-tokens','256','--score-labels','--mechanism','--device','cuda'] for i in range(4)])
source=read_jsonl(archive_runs / 'benchmarks' / 'converted.jsonl'); shardrows=[r for i in range(4) for r in read_jsonl(s1/f'seed_{i}.jsonl')]; byid={r['id']:r for r in shardrows}
assert len(byid)==len(source)==len(shardrows) and set(byid)=={r['id'] for r in source}
rows=[byid[r['id']] for r in source]; write_jsonl(s1/'base_seed.jsonl',rows)
counts=Counter(r['task'] for r in rows if validate_structure(r['completion']) and r.get('prediction') in r['labels'])
classes={t:{r['prediction'] for r in rows if r['task']==t and validate_structure(r['completion']) and r.get('prediction') in r['labels']} for t in {r['task'] for r in rows}}
selected=[r for r in rows if counts[r['task']]>=8 and len(classes[r['task']])>=2]; write_jsonl(s1/'base_seed_diag.jsonl',selected)
counts=Counter(r['task'] for r in selected); assignment=[[] for _ in range(4)]
for t in sorted(counts,key=lambda t:(-counts[t],t)): assignment[min(range(4),key=lambda i:sum(counts[t] for t in assignment[i]))].append(t)
for i,tasks in enumerate(assignment): write_jsonl(s1/f'diag_input_{i}.jsonl',[r for r in selected if r['task'] in tasks])
print('diagnostic input',len(selected),'task allocation',assignment,flush=True)
parallel('diagnose',[[py,'-m','legal_rl.diagnose','--model',model,'--rollouts',str(s1/f'diag_input_{i}.jsonl'),'--oof-folds','4','--fit-probe',str(s1/f'probe_{i}.pkl'),'--output',str(s1/f'oof_{i}.jsonl'),'--device','cuda'] for i in range(4)])
results=[r for i in range(4) for r in read_jsonl(s1/f'oof_{i}.jsonl')]; byid={r['id']:r for r in results}
assert len(byid)==len(selected)==len(results) and set(byid)=={r['id'] for r in selected}
oof=[byid[r['id']] for r in selected]; write_jsonl(s1/'base_oof.jsonl',oof)
bundles=[pickle.loads((s1/f'probe_{i}.pkl').read_bytes()) for i in range(4)]; combined=dict(bundles[0]); combined['tasks']={}; combined['fit_ids']=[]
for b in bundles:
    assert (b['version'],b['model'],b['adapter'])==(combined['version'],combined['model'],combined['adapter']) and not set(b['tasks']) & set(combined['tasks'])
    combined['tasks'].update(b['tasks']); combined['fit_ids'].extend(b['fit_ids'])
combined['fit_ids']=sorted(set(combined['fit_ids'])); (s1/'base_probe.pkl').write_bytes(pickle.dumps(combined))
prepared=prepare_rows(oof,ccr_threshold=a.ccr_threshold,drop_invalid=True)
write_jsonl(s1/'base_prepared.jsonl',prepared)
print('valid',len(prepared),'new quadrants',Counter(r['group'] for r in prepared),'old quadrants',Counter(r['group_old'] for r in prepared),flush=True)
for i in range(4): write_jsonl(s2/'shards'/f'input_{i}.jsonl',prepared[i::4])
parallel('intervene',[[py,'-m','legal_rl.intervene','--model',model,'--data',str(s2/'shards'/f'input_{i}.jsonl'),'--output',str(s2/'shards'/f'output_{i}.jsonl'),'--max-new-tokens','256','--seed','42','--device','cuda'] for i in range(4)])
results=[r for i in range(4) for r in read_jsonl(s2/'shards'/f'output_{i}.jsonl')]; byid={r['id']:r for r in results}
assert len(byid)==len(prepared)==len(results) and set(byid)=={r['id'] for r in prepared}
final=[byid[r['id']] for r in prepared]; write_jsonl(s2/'flip_bottleneck.jsonl',final)
print('intervention statuses',Counter(r['intervention_status'] for r in final),flush=True)
print('EXPERIMENT COMPLETE',flush=True)

# Descriptive report and plotting data, with median and interquartile range for CCR.
import numpy as np
q=('discovery','formal_justification','justification','bypass')
valid=[r for r in final if r.get('intervention_status')=='ok']
lines=['# 新 CCR 实验结果', '', f'温度=1.5，CCR-AUC 阈值={a.ccr_threshold}。',
       f'基线 {len(rows)} 题，有效诊断 {len(prepared)} 题，翻转状态 {dict(Counter(r["intervention_status"] for r in final))}。',
       '', '| 任务 | n | CCR 中位数 | Q1 | Q3 | IQR | discovery | formal_justification | justification | bypass |',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for task in ['全部']+sorted({r['task'] for r in prepared}):
    rs=prepared if task=='全部' else [r for r in prepared if r['task']==task]
    v=np.array([r['CCR_AUC'] for r in rs]); lo, med, hi=np.quantile(v, [.25,.5,.75]); counts=Counter(r['group'] for r in rs)
    lines.append(f'| {task} | {len(rs)} | {med:.6g} | {lo:.6g} | {hi:.6g} | {hi-lo:.6g} | '+' | '.join(str(counts[k]) for k in q)+' |')
lines += ['', '## 离线翻转', '', '| 象限 | 全部 | ok | C 均值 | E 均值 | Q 均值 | |d| 均值 |', '|---|---:|---:|---:|---:|---:|---:|']
for group in q:
    rs=[r for r in valid if r['group']==group]
    vals=[statistics.mean(r[k] for r in rs) for k in ('C','E','Q')]+[statistics.mean(abs(r['d']) for r in rs)] if rs else []
    lines.append(f'| {group} | {sum(r["group"]==group for r in prepared)} | {len(rs)} | '+' | '.join(f'{v:.4f}' for v in vals or [float('nan')]*4)+' |')
lines += ['', '## 连续指标 Spearman 相关', '', '| 样本池 | 指标 | 响应 | n | ρ | p |', '|---|---|---|---:|---:|---:|']
core={'judgment_charge','rule_yn','case_single_choice','qa_single_choice','qa_yn'}
for name, rs in [('核心 5 任务',[r for r in valid if r['task'] in core])]+[(t,[r for r in valid if r['task']==t]) for t in sorted(core)]:
    for metric in ('ECI','CCR_AUC'):
        for target in ('abs_d','Q','C','E'):
            x=[r[metric] for r in rs]; y=[abs(r['d']) if target=='abs_d' else r[target] for r in rs]
            rho,p=spearmanr(x,y) if len(x)>=3 and len(set(x))>1 and len(set(y))>1 else (float('nan'),float('nan'))
            lines.append(f'| {name} | {metric} | {target} | {len(rs)} | {rho:.4f} | {p:.4g} |')
(root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
byid={r['id']:r for r in final}
fields=['id','category','task','dataset','ECI','CCR_AUC','group','correct','bottleneck','bottleneck_fallback','oof_fold','probe_unseen_predicted','probe_unseen_gold','intervention_status','d','C','E','Q']
with (root/'quadrant_points.csv').open('w',encoding='utf-8',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
    for row in prepared:
        flip=byid[row['id']]; data={k:row.get(k) for k in fields}; data['intervention_status']=flip['intervention_status']
        for k in ('d','C','E','Q'): data[k]=flip.get(k) if flip['intervention_status']=='ok' else None
        writer.writerow(data)
