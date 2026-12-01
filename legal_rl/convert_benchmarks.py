"""Convert the sampled A–G legal benchmarks into closed-label JSONL."""
import argparse
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

YES_NO = ['Yes', 'No']
FOUR = list('ABCD')
MULTI = [''.join(c) for n in range(1, 5) for c in itertools.combinations(FOUR, n)]


CONTRACT_NLI_HYPOTHESES = {'contract_nli_confidentiality_of_agreement': 'Receiving Party shall not disclose the fact that Agreement '
                                              'was agreed or negotiated.',
 'contract_nli_explicit_identification': 'All Confidential Information shall be expressly identified by the '
                                         'Disclosing Party.',
 'contract_nli_inclusion_of_verbally_conveyed_information': 'Confidential Information may include verbally '
                                                            'conveyed information.',
 'contract_nli_limited_use': 'Receiving Party shall not use any Confidential Information for any purpose '
                             'other than the purposes stated in Agreement.',
 'contract_nli_no_licensing': 'Agreement shall not grant Receiving Party any right to Confidential '
                              'Information.',
 'contract_nli_notice_on_compelled_disclosure': 'Receiving Party shall notify Disclosing Party in case '
                                                'Receiving Party is required by law, regulation or judicial '
                                                'process to disclose any Confidential Information.',
 'contract_nli_permissible_acquirement_of_similar_information': 'Receiving Party may acquire information '
                                                                'similar to Confidential Information from a '
                                                                'third party.',
 'contract_nli_permissible_copy': 'Receiving Party may create a copy of some Confidential Information in '
                                  'some circumstances.',
 'contract_nli_permissible_development_of_similar_information': 'Receiving Party may independently develop '
                                                                'information similar to Confidential '
                                                                'Information.',
 'contract_nli_permissible_post-agreement_possession': 'Receiving Party may retain some Confidential '
                                                       'Information even after the return or destruction of '
                                                       'Confidential Information.',
 'contract_nli_return_of_confidential_information': 'Receiving Party shall destroy or return some '
                                                    'Confidential Information upon the termination of '
                                                    'Agreement.',
 'contract_nli_sharing_with_employees': 'Receiving Party may share some Confidential Information with some '
                                        "of Receiving Party's employees.",
 'contract_nli_sharing_with_third-parties': 'Receiving Party may share some Confidential Information with '
                                            'some third-parties (including consultants, agents and '
                                            'professional advisors).',
 'contract_nli_survival_of_obligations': 'Some obligations of Agreement may survive termination of '
                                         'Agreement.',
 'contract_nli_none-inclusion_of_non-technical_information': 'Confidential Information shall only include '
                                                             'technical information.',
 'contract_nli_no_reverse_engineering': 'Receiving Party shall not reverse engineer any objects which embody '
                                        "Disclosing Party's Confidential Information.",
 'contract_nli_no_solicitation': "Receiving Party shall not solicit some of Disclosing Party's "
                                 'representatives.'}


def clean_text(text):
    text = re.sub(r'^请阅读以下选择题给出正确选项，不要解释原因。请只给出答案的序号。\s*', '', text)
    text = re.sub(r'^([^\n]*?(?:<eoa>|不要解释原因|只给出答案的序号)[^\n]*\n)', '', text)
    return text.strip()


def convert_one(row, max_chars=None):
    category = row.get('category', '')
    source = row.get('task', '')
    answer = str(row.get('answer', '')).strip()
    text = clean_text(row.get('input', ''))
    if not text:
        raise ValueError('empty input')
    if category == 'A':
        if row.get('dataset') != 'CAIL2018':
            raise ValueError('non-CAIL judgment or mixed format')
        try:
            charges = json.loads(answer)['accusation']
        except (ValueError, KeyError, TypeError):
            raise ValueError('invalid accusation JSON')
        if not isinstance(charges, list) or len(charges) != 1 or not isinstance(charges[0], str) or not charges[0].strip().replace('[', '').replace(']', ''):
            raise ValueError('not exactly one valid accusation')
        task, labels, answer = 'judgment_charge', None, charges[0].strip().replace('[', '').replace(']', '')
    elif category == 'E' or '开放题' in source or 'sara_numeric' in source or '犯罪金额计算' in source or '法条背诵' in source:
        raise ValueError('open-ended or numeric task')
    elif category == 'B' and 'ucc_v_common_law' in source:
        task, labels = 'rule_ucc', ['Common Law', 'UCC']
    elif category in ('B', 'F', 'G') and answer.lower() in ('yes', 'no', 'correct', 'incorrect', 'entailment', 'contradiction'):
        answer = 'Yes' if answer.lower() in ('yes', 'correct', 'entailment') else 'No'
        task = {'B': 'rule_yn', 'F': 'legal_interp_yn', 'G': 'qa_yn'}[category]
        labels = YES_NO
        contract_task = row.get('meta', {}).get('legalbench_task', '')
        if not contract_task.startswith('contract_nli_'):
            contract_task = source.rsplit('/', 1)[-1]
        if category == 'B' and contract_task.startswith('contract_nli_'):
            if not re.search(r'(?i)(?:\[hypothesis\]|\bhypothesis\s*:)[ \t]*\s*\S', text):
                hypothesis = CONTRACT_NLI_HYPOTHESES.get(contract_task)
                if hypothesis is None:
                    raise ValueError('missing_contract_nli_hypothesis')
                text = f'[Clause]\n{text}\n\n[Hypothesis]\n{hypothesis}'
            text += '\n\nDoes the clause entail the hypothesis? (Yes / No)'
        elif category == 'B':
            text += '\nQuestion: Does the text entail or satisfy the description/rule? (Yes / No)'
    elif category == 'F' and answer in ('Relevant', 'Irrelevant'):
        task, labels = 'legal_interp_rel', ['Relevant', 'Irrelevant']
    elif category == 'D':
        if row.get('dataset') == 'CAIL2019-SCM':
            task, labels = 'similar_scm', ['B', 'C']
            if max_chars is not None:
                text = text[:max_chars]
        elif 'scalr' in source:
            task, labels = 'similar_scalr', list('01234')
        else:
            raise ValueError('unknown similarity task')
    elif category in ('C', 'G'):
        if row.get('dataset') == 'LEXam' or re.search(r'(?m)^1\. \[\s*\n2\. ', text):
            raise ValueError('damaged or unsupported numbered choices')
        answer = re.sub(r'^(?:正确答案\s*[:：]\s*|选项\s*)', '', answer).strip(' \t。.,，')
        if not re.fullmatch(r'[A-E]{1,5}', answer) or len(set(answer)) != len(answer):
            raise ValueError('invalid choice answer')
        answer = ''.join(sorted(answer))
        five = category == 'C' and (source.endswith('3_6') or bool(re.search(r'(?m)^\s*\(?E[).:：]', text)))
        if five:
            if len(answer) != 1:
                raise ValueError('unsupported five-choice multiple answer')
            task, labels = 'case_5choice', list('ABCDE')
        elif len(answer) == 1:
            task, labels = ('case_single_choice' if category == 'C' else 'qa_single_choice'), FOUR
        else:
            task, labels = ('case_multi_choice' if category == 'C' else 'qa_multi_choice'), MULTI
        if not all(re.search(r'(?:^|\n|[;；])\s*\(?'+ letter + r'[).:：]', text) for letter in ('ABCDE' if five else 'ABCD')):
            raise ValueError('missing closed choice options')
    else:
        raise ValueError('unsupported or open-ended answer')
    if labels is not None and answer not in labels:
        raise ValueError('answer outside task labels')
    return {'id': row['sample_id'], 'task': task, 'text': text, 'labels': labels,
            'answer': answer, 'category': category, 'dataset': row.get('dataset'),
            'meta': {**row.get('meta', {}), 'source_task': source},
            **{key: row[key] for key in ('question_id', 'case_id', 'split') if row.get(key)}}


def convert(rows, charge_labels=None, max_chars=None, min_task_samples=0):
    if min_task_samples < 0:
        raise ValueError('min_task_samples must be nonnegative')
    kept, dropped = [], []
    for row in rows:
        try:
            kept.append(convert_one(row, max_chars))
        except (ValueError, KeyError, TypeError) as exc:
            dropped.append({'sample_id': row.get('sample_id'), 'reason': str(exc), 'drop_reason': str(exc)})
    task_counts = Counter(r['task'] for r in kept)
    for r in list(kept):
        if task_counts[r['task']] < min_task_samples:
            dropped.append({'sample_id': r['id'], 'reason': 'insufficient_task_samples',
                            'drop_reason': 'insufficient_task_samples'})
            kept.remove(r)
    if charge_labels is not None:
        charge_labels = [x.replace('[', '').replace(']', '') if isinstance(x, str) else x
                         for x in charge_labels]
    charges = sorted({r['answer'] for r in kept if r['task'] == 'judgment_charge'}) if charge_labels is None else charge_labels
    if len(set(charges)) != len(charges) or not all(isinstance(x, str) and x for x in charges):
        raise ValueError('charge labels must be unique nonempty strings')
    labels_by_task = {}
    for r in kept:
        if r['task'] == 'judgment_charge':
            r['labels'] = charges
        if r['answer'] not in r['labels']:
            raise ValueError(f"{r['id']}: answer not in labels")
        if r['task'] in labels_by_task and labels_by_task[r['task']] != r['labels']:
            raise ValueError(f"inconsistent labels for {r['task']}")
        labels_by_task[r['task']] = r['labels']
    return kept, dropped


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', nargs='+', help='raw JSONL files')
    p.add_argument('--output', default='converted.jsonl')
    p.add_argument('--dropped', default='dropped.jsonl')
    p.add_argument('--charge-labels', help='JSON file containing an array of charge strings')
    p.add_argument('--max-chars', type=int, help='truncate SCM input to this many characters')
    p.add_argument('--min-task-samples', type=int, default=0, help='drop tasks with fewer samples (default: 0)')
    args = p.parse_args()
    if args.min_task_samples < 0:
        p.error('--min-task-samples must be nonnegative')
    if args.max_chars is not None and args.max_chars <= 0:
        p.error('--max-chars must be positive')
    paths = [Path(x).resolve() for x in [*args.inputs, args.output, args.dropped]]
    if len(set(paths)) != len(paths):
        p.error('input and output paths must be distinct')
    rows = []
    for path in args.inputs:
        with open(path, encoding='utf-8') as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    charges = json.loads(Path(args.charge_labels).read_text(encoding='utf-8')) if args.charge_labels else None
    if charges is not None and not isinstance(charges, list):
        p.error('--charge-labels must contain a JSON array')
    kept, dropped = convert(rows, charges, args.max_chars, args.min_task_samples)
    for path, data in [(args.output, kept), (args.dropped, dropped)]:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
    counts = defaultdict(Counter)
    for r in kept:
        counts[r['task']][r['answer']] += 1
    for task, labels in sorted(counts.items()):
        print(f'{task}: {sum(labels.values())} {json.dumps(dict(sorted(labels.items())), ensure_ascii=False)}')
    print(f'Retained: {len(kept)}/{len(rows)} ({len(kept)/len(rows)*100 if rows else 0:.2f}%)')


if __name__ == '__main__':
    main()
