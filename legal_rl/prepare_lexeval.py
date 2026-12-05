"""Audit and prepare the frozen LexEval four-choice export for Qwen SFT."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata

from transformers import AutoTokenizer

from .common import parse, prompt_text, read_jsonl, render_prompt, write_jsonl
from .models.config import read_config
from .post_train import DEFAULT_CONFIG, encode_training_row
from .prepare_slja import canonical_completion, sha256, source_key
from .splits import SPLITS, validate_disjoint
from .training_data import load_training_rows


LABELS = list('ABCD')
SPLIT_PRIORITY = ('test', 'dev', 'probe', 'train')
MODEL_DIRS = ('Qwen3.5-4B', 'Qwen3.5-9B')
GENERATION_TOKENS = 512
ANSWER_MARKER = re.compile(r'^\s*(?:正确答案|参考答案|答案|Answer)\s*[:：]\s*[A-D](?![A-Z])', re.I | re.M)


def normalize(text):
    return ''.join(char for char in unicodedata.normalize('NFKC', text).casefold() if char.isalnum())


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def evaluation_row(raw, split):
    question, case, task, labels, answer = source_key(raw)
    options, fact, subset = raw['options'], raw['fact'], raw['meta']['subset']
    if (not all(isinstance(value, str) and value.strip() for value in (question, case, fact, subset))
            or task != 'legal_mcqa' or labels != LABELS or answer not in LABELS
            or list(options) != LABELS or len({normalize(value) for value in options.values()} - {''}) != 4
            or ANSWER_MARKER.search(fact)):
        raise ValueError(f'{split}/{question}: invalid question, options or gold label')
    choices = '\n'.join(f'{label}. {options[label]}' for label in labels)
    if raw['prompt'].partition('\n\n题干：\n')[2] != f'{fact}\n\n选项：\n{choices}':
        raise ValueError(f'{split}/{question}: source prompt differs from the stored question and options')
    if subset == '1_2':
        # The statute-content subset redraws distractors for the same question.
        case = f'lexeval-statute:{digest(normalize(fact))}'
    return dict(question_id=question, case_id=case, task_type=task, text=f'{fact}\n\n{choices}',
                labels=labels, answer=answer, split=split, meta={'subset': subset})


def source_training(source, training, report):
    files = {name: read_jsonl(source / f'{name}.jsonl') for name in ('sft', 'sft_dpo_aligned', 'dpo')}
    sft, aligned, dpo = (files[name] for name in ('sft', 'sft_dpo_aligned', 'dpo'))
    if (len(sft) != report['sft_count'] or len(dpo) != report['dpo_count'] or len(aligned) != len(dpo)):
        raise ValueError('Source SFT and DPO counts differ from the training report')
    for name, rows in files.items():
        identifiers = set()
        for row in rows:
            question = row['question_id']
            original = training.get(question)
            if (question in identifiers or original is None or source_key(row) != source_key(original)
                    or any(row[key] != original[key] for key in ('prompt', 'options', 'sample_id'))
                    or row['meta']['subset'] != original['meta']['subset']):
                raise ValueError(f'{name}/{question}: training row differs from the frozen question')
            identifiers.add(question)
    by_id = {row['question_id']: row for row in sft}
    for row, preference in zip(aligned, dpo, strict=True):
        question = row['question_id']
        if row != by_id.get(question) or (question, row['response']) != (preference['question_id'], preference['chosen']):
            raise ValueError(f'{question}: SFT and DPO exports are misaligned')
    return sft, aligned


def repair_splits(splits, overflow, sft_ids, seed):
    retained = {split: [] for split in SPLIT_PRIORITY}
    excluded = {split: [] for split in SPLIT_PRIORITY}
    owners = {}
    for split in SPLIT_PRIORITY:
        for row in splits[split]:
            if row['question_id'] in overflow:
                excluded[split].append((row, 'prompt_length'))
            elif owners.setdefault(row['case_id'], split) != split:
                excluded[split].append((row, 'cross_split_group'))
            else:
                retained[split].append(row)

    group_sizes = Counter(row['case_id'] for row in retained['train'])
    candidates = {row['question_id']: row for row in retained['train'] if group_sizes[row['case_id']] == 1}
    replacements = []
    for split in SPLIT_PRIORITY[:-1]:
        for old, reason in excluded[split]:
            def priority(row):
                question = row['question_id']
                return (question in sft_ids, row['meta']['subset'] != old['meta']['subset'], digest(f'{seed}:{question}'))

            selected = min((row for row in candidates.values() if row['answer'] == old['answer']),
                           key=priority, default=None)
            if selected is None:
                raise ValueError(f'{split}: no independent replacement for label {old["answer"]}')
            question = selected['question_id']
            del candidates[question]
            retained[split].append({**selected, 'split': split})
            replacements.append(dict(split=split, removed_question_id=old['question_id'], reason=reason,
                                     replacement_question_id=question, from_split='train', answer=old['answer'],
                                     removed_subset=old['meta']['subset'], replacement_subset=selected['meta']['subset']))
    moved = {entry['replacement_question_id'] for entry in replacements}
    retained['train'] = [row for row in retained['train'] if row['question_id'] not in moved]
    exclusions = [dict(split=split, question_id=row['question_id'], reason=reason, case_id=row['case_id'])
                  for split, entries in excluded.items() for row, reason in entries]
    return retained, exclusions, replacements


def validate_views(splits, originals, manifest):
    validate_disjoint(splits)
    seen = {}
    for split, rows in splits.items():
        if split != 'train' and Counter(row['answer'] for row in rows) != manifest['splits'][split]['labels']:
            raise ValueError(f'{split}: repaired label counts differ from frozen quotas')
        for row in rows:
            raw = originals[row['question_id']]
            full = (normalize(raw['fact']), tuple(sorted(map(normalize, raw['options'].values()))))
            for key in (('raw_case', raw['meta']['case_group_id']), ('full_question', full)):
                if seen.setdefault(key, split) != split:
                    raise ValueError(f'{split}/{row["question_id"]}: repeated case or complete question across splits')


def prepare(source, output, models):
    if output.exists():
        raise FileExistsError(f'Use a fresh output directory: {output}')
    manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    report = json.loads((source / 'training_report.json').read_text(encoding='utf-8'))
    hashes = {path.name: sha256(path) for path in sorted(source.glob('*.jsonl'))}
    if (manifest['dataset'] != 'lexeval' or manifest['labels'] != LABELS or manifest['task_type'] != 'legal_mcqa'
            or any(hashes.get(name) != value for name, value in manifest['artifact_sha256'].items())
            or hashes.get('train.jsonl') != report['training_source_sha256']):
        raise ValueError('LexEval source hashes or dataset metadata differ from the manifest')

    original, splits = {}, {}
    for split in SPLITS:
        rows = read_jsonl(source / f'{split}.jsonl')
        expected = manifest['splits'][split]
        if len(rows) != expected['total'] or Counter(row['answer'] for row in rows) != expected['labels']:
            raise ValueError(f'{split}: source size or answer counts differ from the manifest')
        splits[split] = []
        for raw in rows:
            row = evaluation_row(raw, split)
            question = row['question_id']
            if question in original:
                raise ValueError(f'{question}: reused source question ID')
            original[question] = raw
            splits[split].append(row)
    training = {row['question_id']: row for row in splits['train']}
    sft, aligned = source_training(source, {q: original[q] for q in training}, report)
    prompts = {row['question_id']: prompt_text({**row, 'task': row['task_type']})
               for records in splits.values() for row in records}

    sft_rows = {}
    for raw in sft:
        question = raw['question_id']
        response = canonical_completion(raw['response'], LABELS)
        if parse(response, LABELS)[1] != raw['answer']:
            raise ValueError(f'{question}: SFT completion differs from the gold label')
        row = {key: value for key, value in training[question].items() if key != 'text'}
        sft_rows[question] = dict(row, sample_id=raw['sample_id'], prompt=prompts[question], response=response)

    limit = read_config(DEFAULT_CONFIG)['max_seq_length']
    prompt_sizes, sft_sizes, verbalizer_sizes = {}, {}, {}
    for model in MODEL_DIRS:
        tokenizer = AutoTokenizer.from_pretrained(models / model, trust_remote_code=True, local_files_only=True)
        prompt_sizes[model] = {q: len(tokenizer.encode(render_prompt(prompt, tokenizer), add_special_tokens=False))
                               for q, prompt in prompts.items()}
        lengths = {}
        for q, row in sft_rows.items():
            _, prefix, (suffix,) = encode_training_row(row, tokenizer, {'method': 'sft', 'max_seq_length': float('inf')})
            lengths[q] = len(prefix) + len(suffix)
        sft_sizes[model] = lengths
        verbalizer_sizes[model] = [len(tokenizer.encode(' ' + label, add_special_tokens=False)) for label in LABELS]
        if verbalizer_sizes[model] != [1] * len(LABELS):
            raise ValueError(f'{model}: expected one Token for each LexEval verbalizer')

    overflow = {q for sizes in prompt_sizes.values() for q, length in sizes.items()
                if not 0 < length <= limit - GENERATION_TOKENS}
    splits, exclusions, replacements = repair_splits(splits, overflow, sft_rows.keys(), manifest['seed'])
    validate_views(splits, original, manifest)
    train_ids = {row['question_id'] for row in splits['train']}
    sft_overflow = {q: {model: sizes[q] for model, sizes in sft_sizes.items()}
                    for q in sft_rows if any(sizes[q] > limit for sizes in sft_sizes.values())}
    selected = [sft_rows[row['question_id']] for row in aligned
                if row['question_id'] in train_ids and row['question_id'] not in sft_overflow]
    if not selected:
        raise ValueError('No aligned SFT rows remain after repair')
    length_audit = {model: dict(verbalizer_tokens=verbalizer_sizes[model],
                                max_prompt={split: max(sizes[row['question_id']] for row in rows)
                                            for split, rows in splits.items()},
                                max_sft=max(sft_sizes[model][row['question_id']] for row in selected))
                    for model, sizes in prompt_sizes.items()}
    audit = dict(source=str(source.resolve()), source_sha256=hashes, seed=manifest['seed'],
                 length_limit=limit, generation_tokens=GENERATION_TOKENS, token_audit=length_audit,
                 split_counts={split: len(rows) for split, rows in splits.items()},
                 answer_counts={split: Counter(row['answer'] for row in rows) for split, rows in splits.items()},
                 aligned_sft_count=len(selected), exclusions=exclusions, replacements=replacements,
                 prompt_overflow={q: {model: sizes[q] for model, sizes in prompt_sizes.items()} for q in sorted(overflow)},
                 sft_overflow=sft_overflow)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / 'views'
        for split, rows in splits.items():
            write_jsonl(staged / f'{split}.jsonl', rows)
        sft_path = staged / 'sft_dpo_aligned.jsonl'
        write_jsonl(sft_path, selected)
        load_training_rows(sft_path, 'sft', {split: staged / f'{split}.jsonl' for split in SPLIT_PRIORITY[:-1]})
        audit['view_sha256'] = {path.name: sha256(path) for path in sorted(staged.glob('*.jsonl'))}
        (staged / 'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        staged.rename(output)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--models', type=Path, default=Path.home() / 'models')
    args = parser.parse_args()
    audit = prepare(args.source, args.output, args.models)
    print(json.dumps({key: audit[key] for key in ('split_counts', 'aligned_sft_count', 'token_audit')}, indent=2))


if __name__ == '__main__':
    main()
