from collections import Counter

import pytest

from legal_rl.prepare_lexeval import evaluation_row, repair_splits
from legal_rl.splits import validate_disjoint


def question(question_id, split, *, case=None, answer='A', subset='1_2'):
    return dict(question_id=question_id, case_id=case or question_id, answer=answer, split=split,
                meta={'subset': subset})


def test_repair_protects_test_and_replaces_by_label_without_reusing_training_groups():
    splits = {
        'test': [question('test', 'test', case='statute'), question('long', 'test', answer='B', subset='4_1')],
        'dev': [question('dev-copy', 'dev', case='statute')],
        'probe': [question('probe', 'probe', answer='C')],
        'train': [question('train-copy', 'train', case='statute'),
                  question('only-b', 'train', answer='B', subset='4_1'),
                  question('preferred-a', 'train'), question('aligned-a', 'train'),
                  question('linked-1', 'train', case='shared'), question('linked-2', 'train', case='shared')],
    }
    prepared, excluded, replacements = repair_splits(splits, {'long'}, {'aligned-a'}, 42)
    validate_disjoint(prepared)
    for split in ('test', 'dev', 'probe'):
        assert Counter(row['answer'] for row in prepared[split]) == Counter(row['answer'] for row in splits[split])
    assert {row['question_id']: row['reason'] for row in excluded} == {
        'long': 'prompt_length', 'dev-copy': 'cross_split_group', 'train-copy': 'cross_split_group'}
    assert [row['replacement_question_id'] for row in replacements] == ['only-b', 'preferred-a']
    assert [row['question_id'] for row in prepared['train']] == ['aligned-a', 'linked-1', 'linked-2']


def test_statute_variants_share_group_and_keep_the_source_option_order():
    def raw(q, stem, answers):
        labels = list('ABCD')
        options = dict(zip(labels, answers))
        choices = '\n'.join(f'{label}. {text}' for label, text in options.items())
        return dict(question_id=q, task_type='legal_mcqa', labels=labels, answer='A', fact=stem, options=options,
                    meta={'case_group_id': q, 'subset': '1_2'}, prompt=f'template\n\n题干：\n{stem}\n\n选项：\n{choices}')

    a = evaluation_row(raw('a', '法条 １？', ['甲', '乙', '丙', '丁']), 'test')
    b = evaluation_row(raw('b', '法条1?', ['甲', '子', '丑', '寅']), 'train')
    assert a['case_id'] == b['case_id']
    assert a['text'] == '法条 １？\n\nA. 甲\nB. 乙\nC. 丙\nD. 丁'
    bad = raw('c', '法条1?', ['甲', '甲', '丙', '丁'])
    with pytest.raises(ValueError, match='invalid question'):
        evaluation_row(bad, 'test')
