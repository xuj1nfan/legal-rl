"""Validate C/E/Q backfill on CPU and export targeted retries."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import mean
import unicodedata

from transformers import AutoTokenizer

from legal_rl.common import read_jsonl
from legal_rl.intervene import (
    DEFAULT_MAX_TOK_DIFF, PAIRED_CEQ_PROTOCOL, ceq_length_metrics, ceq_length_span, paired_ceq_inputs,
)
from legal_rl.structure import ANY_SLOT, slot_pattern
from scripts.run_slja_qwen import atomic_write


FORMAL_ROOT = Path('runs/qwen-ceq/formal-a')
STAGE_FIELDS = ('dataset', 'model_size', 'method', 'milestone')


def json_lines(rows):
    return ''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in rows).encode()


def stage_key(row):
    return tuple(row[field] for field in STAGE_FIELDS)


def get_tokenizer(model, cache):
    if model not in cache:
        cache[model] = AutoTokenizer.from_pretrained(model, trust_remote_code=True, local_files_only=True)
    return cache[model]


def load_formal_pool(prepared):
    coverage = json.loads((prepared / 'coverage.json').read_text(encoding='utf-8'))
    if coverage.get('protocol') != PAIRED_CEQ_PROTOCOL:
        raise ValueError(f'{prepared}: expected a formal Plan A pool generated with prepare --formal')
    rows = read_jsonl(prepared / 'candidates.jsonl')
    candidates = {row['candidate_id']: row for row in rows}
    mother_rows = read_jsonl(prepared / 'mother.jsonl')
    mothers = {row['candidate_id']: row for row in mother_rows}
    if len(candidates) != len(rows) or len(mothers) != len(mother_rows) or candidates.keys() != mothers.keys():
        raise ValueError(f'{prepared}: mother file and candidate IDs differ or contain duplicates')
    for key, candidate in candidates.items():
        mother = mothers[key]
        if any(mother.get(field) != candidate[field] for field in
               ('text', 'answer', 'prediction', 'orig', 'tok_orig', 'slot', 'r_i', 'polarity')):
            raise ValueError(f'{key}: mother file differs from the frozen candidate')
    return candidates, mothers


def canonical(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


class BackfillError(ValueError):
    def __init__(self, code, detail, lengths=None):
        super().__init__(detail)
        self.code, self.lengths = code, lengths


def compile_backfill(candidate, review):
    source = review.get('source')
    if not isinstance(source, str) or not source.strip():
        raise BackfillError('INVALID_SOURCE', 'source must identify the annotating model or review record')
    reasons = {}
    for name in ('flip', 'ctrl'):
        reason = review.get(name)
        if (not isinstance(reason, str) or not reason.strip() or ANY_SLOT.search(reason)
                or chr(96) * 3 in reason or len(reason.strip().splitlines()) != 1):
            raise BackfillError('INVALID_FORMAT', f'{name} must contain one nonempty reason without slot markers or fences')
        reasons[name] = reason.strip()
    slot, orig = candidate['slot'], candidate['orig']
    match = re.match(rf'({slot_pattern(slot)}\s*)(yes|no)(\s*[:：][ \t]*)', orig, re.I)
    if not match:
        raise ValueError(f'{candidate["candidate_id"]}: invalid frozen binary slot')
    prefix, state, separator = match.groups()
    reason = orig[match.end():].strip()
    versions = {canonical(reason), *(canonical(value) for value in reasons.values())}
    if len(versions) != 3:
        raise BackfillError('REPEATED_TEXT', 'orig, flip and ctrl must have different reason text')
    trailing = orig[len(orig.rstrip()):]
    inverse = {'yes': 'no', 'no': 'yes'}[state.lower()]
    kind = 'harmful' if candidate['r_i'] else 'corrective'
    annotation = dict(slot=slot, original=orig, source=source.strip())
    return {**candidate,
            'flip_annotation': {**annotation, 'kind': kind,
                                'altered': prefix + inverse + separator + reasons['flip'] + trailing},
            'control_annotation': {**annotation, 'kind': 'control',
                                   'altered': prefix + state + separator + reasons['ctrl'] + trailing}}


def check_backfill(candidate, review, tokenizers, max_tok_diff):
    triplet = compile_backfill(candidate, review)
    tokenizer = get_tokenizer(candidate['model'], tokenizers)
    _, _, lengths, _ = paired_ceq_inputs(triplet, tokenizer)
    metrics = ceq_length_metrics(lengths)
    if metrics['tok_orig'] != candidate['tok_orig']:
        raise ValueError(f'{candidate["candidate_id"]}: tokenizer disagrees with the frozen tok_orig')
    if ceq_length_span(lengths) > max_tok_diff:
        raise BackfillError('TOKEN_SPAN_EXCEEDED',
                            f'Token span {ceq_length_span(lengths)} exceeds {max_tok_diff}', metrics)
    return {**triplet, **metrics}


def length_balance(rows):
    result = {}
    for arm in ('flip', 'ctrl'):
        deltas = [row[f'delta_{arm}'] for row in rows]
        result[arm] = dict(n=len(deltas), mean_delta=mean(deltas) if deltas else None, sum_delta=sum(deltas),
                           histogram=dict(sorted(Counter(deltas).items())))
    return result


def balance_targets(accepted, mothers):
    recommendations = {}
    for arm in ('flip', 'ctrl'):
        delta = f'delta_{arm}'
        remaining = sum(row[delta] for row in accepted)
        direction = (remaining > 0) - (remaining < 0)
        for row in sorted(accepted, key=lambda row: -direction * row[delta]):
            if not remaining or direction * row[delta] <= 0:
                break
            adjustment = direction * min(abs(remaining), abs(row[delta]))
            target = recommendations.setdefault(row['candidate_id'], {
                **mothers[row['candidate_id']], 'current_backfill': row, 'reason': 'BALANCE_SIGNED_LENGTH',
            })
            target[f'target_tok_{arm}'] = row[f'tok_{arm}'] - adjustment
            remaining -= adjustment
    return list(recommendations.values())


def backfill_entries(path):
    by_id, retry = defaultdict(list), []
    with path.open(encoding='utf-8-sig') as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                retry.append(dict(reason='INVALID_JSON', input_line=line_number))
                continue
            if not isinstance(row, dict) or not isinstance(row.get('candidate_id'), str) or not row['candidate_id'].strip():
                retry.append(dict(reason='MISSING_CANDIDATE_ID', input_line=line_number))
                continue
            by_id[row['candidate_id']].append((line_number, row))
    return by_id, retry


def validate(prepared, backfill, output, max_tok_diff):
    candidates, mothers = load_formal_pool(prepared)
    if output.resolve() == prepared.resolve():
        raise ValueError('Use a separate validation output directory')
    artifacts = ('accepted.jsonl', 'retry.jsonl', 'length_balance_retry.jsonl', 'validation.summary.json')
    if backfill.resolve() in {(output / name).resolve() for name in artifacts}:
        raise ValueError('The validation output would overwrite its backfill input')
    entries, retry = backfill_entries(backfill)
    tokenizers, accepted = {}, []
    groups = defaultdict(list)
    for candidate_id in sorted(entries.keys() - candidates.keys()):
        retry.append(dict(candidate_id=candidate_id, reason='UNKNOWN_CANDIDATE_ID',
                          input_lines=[line for line, _ in entries[candidate_id]]))
    for candidate_id, candidate in candidates.items():
        records = entries.get(candidate_id, [])
        item = mothers[candidate_id]
        if not records:
            retry.append({**item, 'reason': 'MISSING_BACKFILL'})
            continue
        if len(records) > 1:
            retry.append({**item, 'reason': 'DUPLICATE_CANDIDATE_ID', 'input_lines': [line for line, _ in records]})
            continue
        line, review = records[0]
        if isinstance(review.get('skip_reason'), str) and review['skip_reason'].strip():
            retry.append({**item, 'input_line': line, 'reason': 'MODEL_ABSTAINED', 'detail': review['skip_reason']})
            continue
        try:
            triplet = check_backfill(candidate, review, tokenizers, max_tok_diff)
        except BackfillError as error:
            retry.append({**item, 'input_line': line, 'reason': error.code, 'detail': str(error),
                          'measured_lengths': error.lengths, 'previous_backfill': review})
            continue
        accepted_row = {key: review[key].strip() for key in ('candidate_id', 'flip', 'ctrl', 'source')}
        accepted_row.update({key: triplet[key] for key in ('tok_orig', 'tok_flip', 'tok_ctrl', 'delta_flip', 'delta_ctrl')})
        accepted.append(accepted_row)
        groups[stage_key(candidate)].append(accepted_row)

    summary = dict(protocol=PAIRED_CEQ_PROTOCOL, max_tok_diff=max_tok_diff, n_candidates=len(candidates),
                   n_accepted=len(accepted), retry_counts=dict(Counter(row['reason'] for row in retry)),
                   length_balance=length_balance(accepted),
                   stages=[{**dict(zip(STAGE_FIELDS, key)), 'length_balance': length_balance(rows)}
                           for key, rows in groups.items()])
    atomic_write(output / 'accepted.jsonl', json_lines(accepted))
    atomic_write(output / 'retry.jsonl', json_lines(retry))
    atomic_write(output / 'length_balance_retry.jsonl', json_lines(balance_targets(accepted, mothers)))
    atomic_write(output / 'validation.summary.json', (json.dumps(summary, ensure_ascii=False, indent=2) + '\n').encode())
    print(f'{len(accepted)}/{len(candidates)} accepted; {len(retry)} retry records in {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=FORMAL_ROOT)
    parser.add_argument('--backfill', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-tok-diff', type=int, default=DEFAULT_MAX_TOK_DIFF)
    args = parser.parse_args()
    if args.max_tok_diff < 0:
        parser.error('max-tok-diff must be nonnegative')
    try:
        validate(args.prepared, args.backfill, args.output, args.max_tok_diff)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f'{error}\n')


if __name__ == '__main__':
    main()
