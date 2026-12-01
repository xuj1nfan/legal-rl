"""Complete missing Bench300 ECI/CCR shards and wait for exploratory C/E/Q."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import sys

from legal_rl.common import read_jsonl, write_jsonl
from .wait_bench300_ceq import log, source_shards, wait_for_gpus


RUN_FIELDS = ('model', 'checkpoint_adapter', 'rollout_temperature',
              'rollout_max_new_tokens', 'rollout_seed')
PROTOCOL_FIELDS = ('candidate_protocol', 'intervention', 'CCR_temperature',
                   'ccr_protocol', 'length_norm', 'measure_points', 'record_endpoint_legacy')


def result_path(path):
    return path.with_name(path.name.replace('input_', 'result_', 1))


def checked_results(path, source):
    rows = read_jsonl(path)
    fields = ('id', 'task', 'labels', 'answer')
    if [tuple(r[k] for k in fields) for r in rows] != [tuple(r[k] for k in fields) for r in source]:
        raise ValueError(f'{path}: result IDs, labels or answers do not match the input')
    return rows


def run_config(rows):
    from legal_rl.process_metrics import PROTOCOL
    values = set()
    for row in rows:
        if row.get('candidate_protocol') != PROTOCOL:
            raise ValueError('Existing shards use a historical protocol. Use a fresh run directory.')
        values.add(tuple(row[k] for k in RUN_FIELDS + PROTOCOL_FIELDS))
    if len(values) != 1:
        raise ValueError('Expected existing results from one model and one ECI/CCR protocol')
    return values.pop()


def resume_gpu(gpu, queue, config):
    (model, adapter, temperature, max_tokens, seed, _, _, tau, protocol,
     length_norm, measure_points, endpoint_legacy) = config
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS='1',
               PYTHONUNBUFFERED='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    cmd = [sys.executable, '-m', 'legal_rl.rollouts', '--model', model, '--device', 'cuda:0',
           '--temperature', str(temperature), '--max-new-tokens', str(max_tokens),
           '--seed', str(seed), '--mechanism', '--resume']
    cmd += ['--protocol', protocol.removeprefix('CCR-'), '--tau', str(tau),
            '--measure-points', str(measure_points)]
    if length_norm:
        cmd.append('--length-norm')
    if endpoint_legacy:
        cmd.append('--ccr-endpoint-legacy')
    if adapter is not None:
        cmd += ['--adapter', adapter]
    failures = []
    while True:
        try:
            path, source = queue.get_nowait()
        except Empty:
            return failures
        output = result_path(path)
        pending = output.with_suffix('.pending')
        logfile = output.with_suffix('.resume.log')
        log(f'GPU {gpu}: resuming {path.name}, {len(source)} questions')
        with logfile.open('a', encoding='utf-8') as handle:
            result = subprocess.run([*cmd, '--data', str(path), '--output', str(pending)],
                                    env=env, stdout=handle, stderr=subprocess.STDOUT, check=False)
        if result.returncode:
            reason = f'{path.name} failed on GPU {gpu}; see {logfile}'
            log(reason)
            failures.append(reason)
            continue
        if run_config(checked_results(pending, source)) != config:
            raise ValueError(f'{pending}: scoring protocol differs from existing results')
        pending.replace(output)
        log(f'GPU {gpu}: wrote {output.name}')


def complete(run, gpus):
    shards = source_shards(run)
    existing = [(result_path(path), source) for path, source in shards if result_path(path).is_file()]
    config = run_config(r for path, source in existing for r in checked_results(path, source))
    missing = [(path, source) for path, source in shards if not result_path(path).is_file()]
    log(f'ECI/CCR: keeping {len(existing)} shards, resuming {len(missing)} shards')
    if missing:
        wait_for_gpus(gpus)
        queue = SimpleQueue()
        for item in missing:
            queue.put(item)
        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            jobs = [pool.submit(resume_gpu, gpu, queue, config) for gpu in gpus]
            failures = [reason for job in as_completed(jobs) for reason in job.result()]
        if failures:
            raise RuntimeError('Incomplete ECI/CCR shards:\n' + '\n'.join(failures))

    rows = [r for path, source in shards for r in checked_results(result_path(path), source)]
    if run_config(rows) != config:
        raise ValueError('Combined ECI/CCR outputs mix scoring protocols')
    pending = run / 'rollouts.pending'
    write_jsonl(pending, rows)
    pending.replace(run / 'rollouts.jsonl')
    summary = run / 'summary.pending'
    subprocess.run([sys.executable, '-m', 'legal_rl.analyze', 'mechanism-summary',
                    '--data', str(run / 'rollouts.jsonl'), '--output', str(summary)], check=True)
    summary.replace(run / 'summary.jsonl')
    log(f'ECI/CCR complete: {len(rows)} questions. Starting or joining C/E/Q.')
    subprocess.run([sys.executable, '-u', '-m', 'archive.legacy.scripts.wait_bench300_ceq', str(run),
                    '--gpus', *gpus], check=True)
    log('ECI/CCR and C/E/Q complete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    with (run / 'resume.watch.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f'A resume job is already running for {run}\n')
        complete(run, ['0', '1', '2', '3'])


if __name__ == '__main__':
    main()
