"""Wait for a sharded mechanism run, then run offline exploratory C/E/Q."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

from legal_rl.common import SLOTS, read_jsonl, write_jsonl


POLL_SECONDS = 15
IDLE_MEMORY_MIB = 1024
TAU_FLIP = 1.0
PROTOCOL = 'exploratory_yes_no_slot_flip'


def log(message):
    print(f'{datetime.now().astimezone().isoformat(timespec="seconds")}  {message}', flush=True)


def source_shards(run):
    shards = [(path, read_jsonl(path)) for path in sorted(run.glob('input_*.jsonl'))]
    if not shards:
        raise ValueError(f'No input_*.jsonl shards in {run}')
    ids = [row['id'] for _, rows in shards for row in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f'{run}: input question IDs must be nonempty and unique')
    return shards


def wait_for_rollouts(run, shards):
    expected = {r['id']: (r['task'], r['labels'], r['answer']) for _, rs in shards for r in rs}
    expected_tasks = Counter(task for task, _, _ in expected.values())
    results = [run / path.name.replace('input_', 'result_', 1) for path, _ in shards]
    summary = run / 'summary.jsonl'
    merged = run / 'rollouts.jsonl'
    previous_progress = None
    while True:
        finished = sum(path.is_file() for path in results)
        if finished != previous_progress:
            log(f'ECI/CCR shards written: {finished}/{len(results)}')
            previous_progress = finished
        if finished == len(results) and merged.is_file() and summary.is_file():
            text = summary.read_text(encoding='utf-8')
            lines = text.splitlines()
            if len(lines) == len(expected_tasks) and text.endswith('\n'):
                counts = {r['task']: r['n'] for r in map(json.loads, lines)}
                if counts != expected_tasks:
                    raise ValueError('ECI/CCR summary task counts do not match the input shards')
                rows = read_jsonl(merged)
                actual = {r['id']: (r['task'], r['labels'], r['answer']) for r in rows}
                if len(rows) != len(expected) or actual != expected:
                    raise ValueError('Merged ECI/CCR results do not match the input question IDs and labels')
                log(f'ECI/CCR complete: {len(rows)} questions')
                return {r['id']: r for r in rows}
        time.sleep(POLL_SECONDS)


def nvidia_rows(query):
    output = subprocess.check_output(['nvidia-smi', query, '--format=csv,noheader,nounits'], text=True)
    return list(csv.reader(output.splitlines(), skipinitialspace=True))


def wait_for_gpus(gpus):
    previous = None
    while True:
        devices = {index: (uuid, int(used)) for index, uuid, used in
                   nvidia_rows('--query-gpu=index,uuid,memory.used')}
        if set(gpus) - devices.keys():
            raise ValueError(f'GPU IDs not found: {sorted(set(gpus) - devices.keys())}')
        active = {uuid for uuid, _ in nvidia_rows('--query-compute-apps=gpu_uuid,pid')}
        busy = [gpu for gpu in gpus if devices[gpu][0] in active or devices[gpu][1] > IDLE_MEMORY_MIB]
        if not busy:
            log(f'GPUs {", ".join(gpus)} are idle')
            return
        if busy != previous:
            log(f'Waiting for GPUs: {", ".join(busy)}')
            previous = busy
        time.sleep(POLL_SECONDS)


def skip_reason(row, slot):
    if row['eci_status'] != 'ok':
        return 'invalid_original_final'
    if slot not in row.get('slot_offsets', {}):
        return 'missing_slot'
    if row['slots'][slot] == 'unknown':
        return 'unknown_slot_state'
    return None


def run_gpu(gpu, shards, originals, out, slot, model_args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    failures = []
    for path, source in shards:
        rows = [originals[r['id']] for r in source]
        selected = [row for row in rows if skip_reason(row, slot) is None]
        dest = out / path.name.replace('input_', 'flips_', 1)
        if dest.exists():
            continue
        if not selected:
            write_jsonl(dest, [])
            continue
        log(f'GPU {gpu}: {path.name}, {len(selected)}/{len(rows)} eligible')
        prepared = out / path.name
        write_jsonl(prepared, selected)
        pending = dest.with_suffix('.pending')
        logfile = dest.with_suffix('.log')
        cmd = [sys.executable, '-m', 'legal_rl.intervene', *model_args, '--data', str(prepared),
               '--output', str(pending), '--device', 'cuda:0', '--slot', slot,
               '--flip-unknown', 'skip', '--tau', str(TAU_FLIP), '--resume']
        with logfile.open('a', encoding='utf-8') as handle:
            result = subprocess.run(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT, check=False)
        if result.returncode:
            reason = f'{path.name} failed on GPU {gpu}; see {logfile}'
            log(reason)
            failures.append(reason)
            continue
        if [r['id'] for r in read_jsonl(pending)] != [r['id'] for r in selected]:
            raise ValueError(f'{pending}: C/E/Q result IDs do not match its input')
        pending.replace(dest)
    return failures


def summarize(rows, slot, task=None):
    statuses = Counter(r['intervention_status'] for r in rows)
    valid = [r for r in rows if r['intervention_status'] == 'ok']
    cohorts = {'C': [r for r in valid if r['correct']],
               'E': [r for r in valid if not r['correct']], 'Q': valid}
    summary = dict(scope='overall' if task is None else 'task', task=task, slot=slot, protocol=PROTOCOL,
                   tau_flip=TAU_FLIP, n=len(rows), valid=len(valid),
                   coverage=len(valid) / len(rows), status_counts=dict(statuses))
    for metric, cohort in cohorts.items():
        summary[metric + '_n'] = len(cohort)
        summary[metric] = mean(r[metric] for r in cohort) if cohort else None
    return summary


def finish(out, shards, originals, slot):
    rows = []
    for path, source in shards:
        dest = out / path.name.replace('input_', 'flips_', 1)
        measured = {r['id']: r for r in read_jsonl(dest)}
        for item in source:
            original = originals[item['id']]
            reason = skip_reason(original, slot)
            row = measured[item['id']] if reason is None else {
                **original, 'intervention_status': reason, 'intervention_slot': slot,
                'offline_intervention': True, 'C': None, 'E': None, 'Q': None, 'd': None,
            }
            rows.append({'C': None, 'E': None, 'Q': None, 'd': None, **row,
                         'behavior_protocol': PROTOCOL, 'tau_flip': TAU_FLIP})
    groups = defaultdict(list)
    for row in rows:
        groups[row['task']].append(row)
    write_jsonl(out / 'ceq.jsonl', rows)
    summaries = [summarize(rows, slot)] + [summarize(groups[task], slot, task) for task in sorted(groups)]
    pending = out / 'ceq_summary.pending'
    write_jsonl(pending, summaries)
    pending.replace(out / 'ceq_summary.jsonl')
    log(f'C/E/Q complete: {summaries[0]["valid"]}/{len(rows)} valid, {out / "ceq_summary.jsonl"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--slot', choices=SLOTS, default='rule')
    parser.add_argument('--gpus', nargs='+', default=['0', '1', '2', '3'])
    args = parser.parse_args()
    if len(set(args.gpus)) != len(args.gpus):
        parser.error('--gpus must list distinct devices')
    run = args.run.resolve()
    shards = source_shards(run)
    out = run / f'ceq_exploratory_{args.slot}'
    out.mkdir(exist_ok=True)
    with (run / 'ceq.watch.lock').open('a') as lock:
        log(f'Waiting for C/E/Q lock in {run}')
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (out / 'ceq_summary.jsonl').is_file():
            log(f'C/E/Q already complete: {out / "ceq_summary.jsonl"}')
            return
        originals = wait_for_rollouts(run, shards)
        configs = {(r['model'], r['checkpoint_adapter'], r['rollout_seed'], r['rollout_max_new_tokens'])
                   for r in originals.values()}
        if len(configs) != 1:
            raise ValueError('C/E/Q requires one model checkpoint and generation setting per run')
        model, adapter, seed, max_tokens = configs.pop()
        model_args = ['--model', model, '--seed', str(seed), '--max-new-tokens', str(max_tokens)]
        if adapter is not None:
            model_args += ['--adapter', adapter]
        wait_for_gpus(args.gpus)
        with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            jobs = [pool.submit(run_gpu, gpu, shards[i::len(args.gpus)], originals, out, args.slot, model_args)
                    for i, gpu in enumerate(args.gpus)]
            failures = [reason for job in as_completed(jobs) for reason in job.result()]
        if failures:
            raise RuntimeError('Incomplete C/E/Q shards:\n' + '\n'.join(failures))
        finish(out, shards, originals, args.slot)


if __name__ == '__main__':
    main()
