"""Backfill the formal C/E/Q pool with the signed-in Codex CLI."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from legal_rl.common import read_jsonl
from scripts.batch_qwen_ceq_backfill import Collection, collect, compact, index_rows, instructions, load_pack, pack
from scripts.run_slja_qwen import atomic_write
from scripts.validate_qwen_ceq import FORMAL_ROOT, json_lines


FIELDS = ('candidate_id', 'flip', 'ctrl', 'skip_reason')
ROW_SCHEMA = dict(
    type='object', required=list(FIELDS), additionalProperties=False,
    properties={field: {'type': 'string' if field == 'candidate_id' else ['string', 'null']}
                for field in FIELDS},
)
SCHEMA = dict(type='object', required=['records'], additionalProperties=False,
              properties={'records': {'type': 'array', 'items': ROW_SCHEMA}})


def annotate_batch(rows, result, schema, max_tok_diff, codex_options, source):
    saved = index_rows(read_jsonl(result)) if result.exists() else {}
    if saved.keys() - rows.keys():
        raise ValueError(f'{result}: saved IDs are outside this batch')
    log_path = result.with_suffix('.log')
    batch_source = f'{source}:{result.parent.parent.name}/{result.stem}'
    for _ in range(2):
        missing = {key: row for key, row in rows.items() if key not in saved}
        if not missing:
            return
        prompt = instructions(max_tok_diff) + (
            '\n请直接返回 records 数组，每道题一条，完整复制 candidate_id。成功时填写 flip 和 ctrl，'
            'skip_reason 为 null。不能有效干预时填写具体 skip_reason，flip 和 ctrl 为 null。'
            '\n\n实际题目 JSONL\n'
        ) + json_lines(missing.values()).decode()
        with TemporaryDirectory() as tmp, log_path.open('ab') as log:
            reply = Path(tmp) / 'reply.json'
            command = ['codex', 'exec', '--sandbox', 'read-only', '--ephemeral',
                       '--output-schema', str(schema), '--output-last-message', str(reply), *codex_options]
            process = subprocess.run([*command, '-'], input=prompt.encode(), stdout=log, stderr=log)
            if process.returncode:
                raise ValueError(f'Codex exited with status {process.returncode}; see {log_path}')
            try:
                records = json.loads(reply.read_text(encoding='utf-8'))['records']
                if not isinstance(records, list):
                    raise ValueError('Expected a records array')
            except (OSError, KeyError, TypeError, ValueError) as error:
                print(f'{result.stem}: incomplete Codex reply ({error}); see {log_path}', flush=True)
                continue
        received = Collection({}, missing)
        for index, record in enumerate(records, 1):
            if isinstance(record, dict):
                received.add(log_path, index, compact({**record, 'source': batch_source}))
        saved.update((key, row) for key, row in received.rows.items() if key not in received.conflicts)
        atomic_write(result, json_lines(saved.values()))
    if saved.keys() != rows.keys():
        raise ValueError(f'{result}: saved {len(saved)}/{len(rows)} records; rerun to resume')


def annotate_round(prepared, pack_path, work, schema, codex_options, source):
    manifest, _, pending = load_pack(pack_path)
    batches = manifest['web_batches']
    if sum(batch['n'] for batch in batches) != len(pending):
        raise ValueError(f'{pack_path}: inconsistent batch sizes')
    checked = work / 'checked'
    if checked.exists():
        return checked
    results = work / 'batches'
    results.mkdir(parents=True, exist_ok=True)
    if not batches:
        atomic_write(results / 'empty.jsonl', b'')
    ids = list(pending)
    offset = 0
    for number, batch in enumerate(batches, 1):
        stop = offset + batch['n']
        rows = {key: pending[key] for key in ids[offset:stop]}
        print(f'{work.name} · {number}/{len(batches)} · {len(rows)} records', flush=True)
        annotate_batch(rows, results / f'{number:03d}.jsonl', schema, manifest['max_tok_diff'],
                       codex_options, source)
        offset = stop
    with TemporaryDirectory(dir=work) as tmp:
        staged = Path(tmp) / 'checked'
        collect(argparse.Namespace(pack=pack_path, prepared=prepared, results=[results], output=staged))
        staged.rename(checked)
    return checked


def run(args):
    status = subprocess.run(['codex', 'login', 'status'], capture_output=True, text=True)
    if status.returncode or 'Logged in using ChatGPT' not in status.stdout + status.stderr:
        raise ValueError('Sign in to Codex with ChatGPT using codex login, then rerun')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / '.lock').open('a') as lock, TemporaryDirectory() as tmp:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f'A Codex backfill is already running in {args.output}') from error
        setup = args.output / 'settings.json'
        settings = dict(model=args.model, reasoning_effort=args.reasoning_effort, pack=str(args.pack.resolve()),
                        prepared=str(args.prepared.resolve()))
        if setup.exists() and json.loads(setup.read_text(encoding='utf-8')) != settings:
            raise ValueError(f'{args.output}: resume with the same pool and model, or use a new output directory')
        atomic_write(setup, json_lines([settings]))
        schema = Path(tmp) / 'schema.json'
        atomic_write(schema, json_lines([SCHEMA]))

        options = ['--model', args.model] if args.model else []
        if args.reasoning_effort:
            options.extend(['--config', f'model_reasoning_effort="{args.reasoning_effort}"'])
        source = f'codex:{args.model or "configured-model"}:{args.reasoning_effort or "configured-effort"}'
        checked = annotate_round(args.prepared, args.pack, args.output / 'first-pass', schema, options, source)
        carry = checked / 'carry.jsonl'
        retries = checked / 'validation' / 'retry.jsonl'
        manifest, _, pending = load_pack(args.pack)
        needs_retry = any(row.get('candidate_id') in pending and row['reason'] != 'MODEL_ABSTAINED'
                          for row in read_jsonl(retries))
        if needs_retry:
            retry_pack = args.output / 'retry-pack'
            if not retry_pack.exists():
                pack(argparse.Namespace(prepared=args.prepared, ready=carry, feedback=retries,
                                        output=retry_pack, archive=None, max_rows=80, max_input_tokens=60_000,
                                        max_tok_diff=manifest['max_tok_diff']))
            checked = annotate_round(args.prepared, retry_pack, args.output / 'token-retry', schema, options, source)
        validation = checked / 'validation'
        for name in ('accepted.jsonl', 'retry.jsonl', 'validation.summary.json', 'length_balance_retry.jsonl'):
            atomic_write(args.output / name, (validation / name).read_bytes())
        print(f'Validation results: {args.output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=FORMAL_ROOT)
    parser.add_argument('--pack', type=Path, default=FORMAL_ROOT / 'bulk-backfill')
    parser.add_argument('--output', type=Path, default=FORMAL_ROOT / 'codex-backfill')
    parser.add_argument('--model', help='override the model configured in Codex')
    parser.add_argument('--reasoning-effort', choices=('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'),
                        help='override the reasoning effort configured in Codex')
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f'{error}\n')


if __name__ == '__main__':
    main()
