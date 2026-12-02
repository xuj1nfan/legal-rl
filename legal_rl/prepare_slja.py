"""Convert a frozen SLJA export to the shared FLIP evaluation and training schema."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .common import parse, prompt_text, read_jsonl, write_jsonl
from .splits import SPLITS, validate_disjoint
from .structure import ANY_SLOT, MARKERS, SLOTS
from .training_data import load_training_rows
from .verifiers.legal_verifier import canonical_format


STATES_BY_SLOT = {
    'facts': {'成立': 'yes', '不成立': 'no'},
    'rule': {'满足': 'yes', '不满足': 'no'},
    'exception': {'保留': 'yes', '排除': 'no'},
}
SOURCE_STATE = re.compile(r'状态\s*[:：]\s*(?P<state>[\u4e00-\u9fff]+)\s*[。.]?\s*\Z')
FACT_SEPARATOR = '\n\n案情：\n'
LOCAL_NEGATIVE_CHANGES = {'shortcut': ('exception',), 'anti_relay': ('final',)}
TRAINING_FILES = {
    'sft': ('sft', ('response',)),
    'dpo': ('dpo', ('chosen', 'rejected')),
    'grpo': ('grpo', ()),
    'sft_dpo_aligned': ('sft', ('response',)),
    'grpo_sft_dpo_aligned': ('grpo', ()),
}


def canonical_completion(text, labels):
    markers = list(ANY_SLOT.finditer(text))
    if [match.group(1) for match in markers] != list(MARKERS.values()) or text[:markers[0].start()].strip():
        raise ValueError('Expected exactly four ordered Chinese slot headings')
    lines = []
    for slot, start, end in zip(SLOTS, markers, markers[1:]):
        body = text[start.end():end.start()]
        match = SOURCE_STATE.search(body)
        if match is None or match['state'] not in STATES_BY_SLOT[slot]:
            raise ValueError(f'Unexpected source state in {slot}')
        reason = body[:match.start()].strip()
        lines.append(f'[{MARKERS[slot]}] {STATES_BY_SLOT[slot][match["state"]]}: {reason}')
    label = text[markers[-1].end():].strip()
    completion = '\n'.join([*lines, f'[{MARKERS["final"]}] {label}'])
    if label not in labels or not canonical_format(completion):
        raise ValueError('Missing reasoning or a single legal final label')
    return completion


def source_key(row):
    return (row['question_id'], row['meta']['case_group_id'], row['task_type'], row['labels'], row['answer'])


def evaluation_rows(source_rows, split, manifest):
    rows = []
    for row in source_rows:
        question, case, task, labels, answer = source_key(row)
        fact = row['fact']
        if (not question or not isinstance(case, str) or not case.strip()
                or (task, labels) != (manifest['task_type'], manifest['labels']) or answer not in labels
                or not fact.strip() or row['prompt'].partition(FACT_SEPARATOR)[2] != fact):
            raise ValueError(f'{split}/{question}: inconsistent case, fact or candidate metadata')
        rows.append(dict(question_id=question, case_id=case, task_type=task, text=fact,
                         labels=labels, answer=answer, split=split))
    expected = manifest['splits'][split]
    if (len({row['question_id'] for row in rows}) != len(rows) or len(rows) != expected['total']
            or Counter(row['answer'] for row in rows) != expected['labels']):
        raise ValueError(f'{split}: split size, question uniqueness or label counts differ from the manifest')
    return rows


def training_rows(source, name, fields, train):
    rows = []
    for raw in read_jsonl(source / f'{name}.jsonl'):
        question = raw['question_id']
        row, original_prompt, normalized_prompt = train[question]
        case, task, labels, answer = (row[key] for key in ('case_id', 'task_type', 'labels', 'answer'))
        if source_key(raw) != (question, case, task, labels, answer) or raw['prompt'] != original_prompt:
            raise ValueError(f'{name}/{question}: training metadata differs from the frozen question')
        result = {key: value for key, value in row.items() if key != 'text'}
        result.update(sample_id=raw['sample_id'], prompt=normalized_prompt)
        try:
            result.update({key: canonical_completion(raw[key], labels) for key in fields})
        except ValueError as error:
            raise ValueError(f'{name}/{question}: {error}') from error
        if fields and parse(result[fields[0]], labels)[1] != answer:
            raise ValueError(f'{name}/{question}: preferred completion differs from gold')
        if name == 'dpo':
            kind, origin = (raw['meta'][key] for key in ('negative_type', 'negative_source'))
            rejected_is_gold = parse(result['rejected'], labels)[1] == answer
            if kind not in ('hard', 'anti_relay', 'shortcut') or rejected_is_gold != (kind == 'shortcut'):
                raise ValueError(f'{name}/{question}: unexpected negative type or final label')
            chosen = ANY_SLOT.split(result['chosen'])[2::2]
            rejected = ANY_SLOT.split(result['rejected'])[2::2]
            changed_slots = tuple(slot for slot, before, after in zip(MARKERS, chosen, rejected) if before != after)
            if kind in LOCAL_NEGATIVE_CHANGES and changed_slots != LOCAL_NEGATIVE_CHANGES[kind]:
                raise ValueError(f'{name}/{question}: {kind} changed unexpected slots')
            relative_gap = abs(len(raw['chosen']) - len(raw['rejected'])) / len(raw['chosen'])
            result['meta'] = dict(negative_type=kind, negative_source=origin,
                                  source_relative_length_gap=relative_gap,
                                  source_relaxed_length=relative_gap > 0.15)
        rows.append(result)
    return rows


def audit_preferences(dpo, report):
    types = Counter(row['meta']['negative_type'] for row in dpo)
    origins = Counter(row['meta']['negative_source'] for row in dpo)
    relaxed = Counter(row['meta']['negative_type'] for row in dpo if row['meta']['source_relaxed_length'])
    if (types != report['exported_negatives'] or origins != report['exported_negative_sources']
            or sum(relaxed.values()) != report['relaxed_length_pairs']):
        raise ValueError('DPO negative composition or length relaxation differs from the source report')
    chosen = sum(len(row['chosen']) for row in dpo) / len(dpo)
    rejected = sum(len(row['rejected']) for row in dpo) / len(dpo)
    return dict(negative_types=types, negative_sources=origins, source_relaxed_by_type=relaxed,
                source_relaxed_relative_cutoff=0.15, source_pilot_checks_passed=report['pilot_checks_passed'],
                source_sft_slots_below_60=report['sft_slots_below_60'], canonical_mean_chosen_chars=chosen,
                canonical_mean_rejected_chars=rejected, canonical_relative_mean_gap=abs(chosen - rejected) / chosen)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(source, output):
    if output.exists():
        raise FileExistsError(f'Use a fresh output directory: {output}')
    manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    report = json.loads((source / 'training_report.json').read_text(encoding='utf-8'))
    names = [*SPLITS, *TRAINING_FILES]
    source_hashes = {f'{name}.jsonl': sha256(source / f'{name}.jsonl') for name in names}
    if (any(source_hashes[name] != digest for name, digest in manifest['artifact_sha256'].items())
            or source_hashes['train.jsonl'] != report['training_source_sha256']):
        raise ValueError('SLJA source files do not match the recorded hashes')

    originals = {split: read_jsonl(source / f'{split}.jsonl') for split in SPLITS}
    splits = {split: evaluation_rows(rows, split, manifest) for split, rows in originals.items()}
    validate_disjoint(splits)
    train = {row['question_id']: (row, raw['prompt'], prompt_text({**row, 'task': row['task_type']}))
             for row, raw in zip(splits['train'], originals['train'], strict=True)}
    training = {name: training_rows(source, name, fields, train) for name, (_, fields) in TRAINING_FILES.items()}
    dpo = training['dpo']
    if (len(training['sft']) != report['sft_count'] or len(dpo) != report['dpo_count']
            or len(training['grpo']) != len(train)):
        raise ValueError('Training sizes do not match the source report')
    if [row['question_id'] for row in training['grpo']] != list(train):
        raise ValueError('Full GRPO must contain the ordered frozen training set')
    sft = {row['question_id']: row for row in training['sft']}
    grpo = {row['question_id']: row for row in training['grpo']}
    dpo_ids = [row['question_id'] for row in dpo]
    if (training['sft_dpo_aligned'] != [sft[question] for question in dpo_ids]
            or training['grpo_sft_dpo_aligned'] != [grpo[question] for question in dpo_ids]
            or any(row['chosen'] != sft[row['question_id']]['response'] for row in dpo)):
        raise ValueError('SFT, DPO and GRPO alignment differs from the frozen export')
    preferences = audit_preferences(dpo, report)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / 'views'
        for name, rows in {**splits, **training}.items():
            write_jsonl(staged / f'{name}.jsonl', rows)
        other_splits = {split: staged / f'{split}.jsonl' for split in SPLITS if split != 'train'}
        for name, (method, _) in TRAINING_FILES.items():
            load_training_rows(staged / f'{name}.jsonl', method, other_splits)
        audit = dict(source=str(source.resolve()), source_sha256=source_hashes, labels=manifest['labels'],
                     split_counts={name: len(rows) for name, rows in splits.items()},
                     training_counts={name: len(rows) for name, rows in training.items()},
                     state_mapping=STATES_BY_SLOT, preferences=preferences,
                     view_sha256={f'{name}.jsonl': sha256(staged / f'{name}.jsonl') for name in names})
        (staged / 'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        staged.rename(output)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit = prepare(args.source, args.output)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
