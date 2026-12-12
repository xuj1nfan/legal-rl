import json
from math import tanh
from unittest.mock import patch

import pytest

from legal_rl import intervene
from scripts.analyze_qwen_ceq_lengths import length_correlations
from scripts.run_qwen_ceq import sample_cohorts, summarize
from scripts.validate_qwen_ceq import json_lines, validate


class LengthTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text)


def candidate():
    original = '[exception] no: base\n'
    annotation = dict(slot='exception', original=original, source='test')
    return dict(
        id='test-question', candidate_id='test-question', dataset='slja', model_size='4b',
        method='base', milestone=0, task='charge_prediction', checkpoint='test-model',
        base_quadrant='discovery', answer='A', prediction='A', labels=['A', 'B'],
        completion='[facts] yes: fact\n[rule] yes: rule\n' + original + '[final] A',
        flip_annotation={**annotation, 'kind': 'harmful', 'altered': '[exception] yes: bad\n'},
        control_annotation={**annotation, 'kind': 'control', 'altered': '[exception] no: same\n'},
    )


def test_paired_ceq_uses_the_saved_original_and_generates_only_the_edits():
    row = candidate()
    with patch.object(intervene, 'prompt', return_value='prompt\n'), patch.object(
        intervene, 'generate', side_effect=[['[final] B'], ['[final] A']]
    ) as generate, patch.object(intervene, 'label_logprobs', side_effect=[[-1.0], [-2.0], [-1.0]]) as score:
        result = intervene.paired_ceq_row(None, LengthTokenizer(), row, tau=1.0, max_new_tokens=512)

    assert result['original_completion'] == row['completion']
    assert result['original_prediction'] == 'A'
    assert result['intervention_status'] == 'ok'
    assert result['C'] == pytest.approx(tanh(1.0))
    assert result['E'] is None
    assert (result['Q'], result['Q_ctrl'], result['Q_net']) == (1.0, 0.0, 1.0)
    assert len(set(result['prefix_token_counts'].values())) == 1
    assert (result['delta_flip'], result['delta_ctrl']) == (0, 0)
    assert generate.call_count == 2
    assert score.call_count == 3
    assert all(call.args[-1] == ['A'] and not call.kwargs['normalize'] for call in score.call_args_list)


def test_prefix_span_beyond_tolerance_fails_before_generating():
    row = candidate()
    row['control_annotation']['altered'] = '[exception] no: much longer reason\n'
    with patch.object(intervene, 'prompt', return_value='prompt\n'), patch.object(intervene, 'generate') as generate:
        with pytest.raises(ValueError, match='token span exceeds 3'):
            intervene.paired_ceq_row(None, LengthTokenizer(), row, tau=1.0, max_new_tokens=512)
    generate.assert_not_called()


def test_formal_summary_uses_the_same_three_arm_intersection_for_every_metric():
    row = candidate()
    valid = {**row, 'intervention_status': 'ok', 'C': 0.3, 'E': None, 'Q': 0.0, 'Q_ctrl': 1.0,
             'delta_flip': 1, 'delta_ctrl': -1,
             'arm_statuses': {'original': 'ok', 'flip': 'ok', 'control': 'ok'}}
    invalid = {**row, 'candidate_id': 'other-question', 'intervention_status': 'invalid_triplet',
               'C': None, 'E': None, 'Q': None, 'Q_ctrl': None,
               'delta_flip': 2, 'delta_ctrl': 1,
               'arm_statuses': {'original': 'ok', 'flip': 'ok', 'control': 'invalid_final'}}
    all_questions, _ = summarize([valid, invalid])
    assert (all_questions['n'], all_questions['valid'], all_questions['coverage']) == (2, 1, 0.5)
    assert all_questions['arm_valid_n'] == {'original': 2, 'flip': 2, 'control': 1}
    assert (all_questions['C'], all_questions['C_n'], all_questions['E'], all_questions['E_n']) == (0.3, 1, None, 0)
    assert (all_questions['Q'], all_questions['Q_ctrl'], all_questions['Q_net']) == (0.0, 1.0, -1.0)
    assert all(all_questions[f'{metric}_n'] == 1 for metric in ('Q', 'Q_ctrl', 'Q_net'))
    assert all_questions['submitted_length_balance']['ctrl']['mean_delta'] == 0
    assert all_questions['paired_valid_length_balance']['ctrl']['mean_delta'] == -1


def test_within_polarity_backfill_does_not_substitute_correct_answers_for_wrong_answers():
    from collections import defaultdict

    cohorts = defaultdict(list, {('discovery', True): ['c1', 'c2', 'c3', 'c4', 'c5'],
                                ('bypass', False): ['e1', 'e2']})
    assert sample_cohorts(cohorts, quota=1, redistribute=True) == ['c1', 'c2', 'c3', 'c4', 'e1', 'e2']


def test_backfill_validation_exports_retry_reasons_and_balance_targets(tmp_path):
    prepared, output = tmp_path / 'prepared', tmp_path / 'validation'
    prepared.mkdir()
    row = candidate()
    with patch.object(intervene, 'prompt', return_value='prompt\n'):
        _, _, lengths, _ = intervene.paired_ceq_inputs(row, LengthTokenizer())
    base = {**row, 'text': 'question', 'model': 'test-model', 'slot': 'exception', 'r_i': 1,
            'orig': row['flip_annotation']['original'], 'polarity': 'adv', 'tok_orig': lengths['original']}
    candidates = [{**base, 'candidate_id': key} for key in ('valid', 'repeated', 'long', 'missing')]
    (prepared / 'coverage.json').write_text(json.dumps({'protocol': intervene.PAIRED_CEQ_PROTOCOL}))
    (prepared / 'candidates.jsonl').write_bytes(json_lines(candidates))
    (prepared / 'mother.jsonl').write_bytes(json_lines(candidates))
    reviews = [
        dict(candidate_id='valid', flip='new', ctrl='same!', source='synthetic'),
        dict(candidate_id='repeated', flip=' BASE ', ctrl='same', source='synthetic'),
        dict(candidate_id='long', flip='a much longer replacement', ctrl='same', source='synthetic'),
    ]
    path = tmp_path / 'backfill.jsonl'
    path.write_bytes(json_lines(reviews))
    with patch.object(intervene, 'prompt', return_value='prompt\n'), patch(
        'scripts.validate_qwen_ceq.get_tokenizer', return_value=LengthTokenizer()
    ):
        validate(prepared, path, output, max_tok_diff=3)
    summary = json.loads((output / 'validation.summary.json').read_text())
    assert summary['n_accepted'] == 1
    assert summary['retry_counts'] == {'REPEATED_TEXT': 1, 'TOKEN_SPAN_EXCEEDED': 1, 'MISSING_BACKFILL': 1}
    assert summary['length_balance']['ctrl']['mean_delta'] == 1
    target = json.loads((output / 'length_balance_retry.jsonl').read_text())
    assert target['target_tok_ctrl'] == base['tok_orig']


def test_length_correlations_use_paired_valid_scores_and_mark_constants_undefined():
    rows = [{**candidate(), 'protocol': intervene.PAIRED_CEQ_PROTOCOL, 'polarity': 'adv',
             'intervention_status': 'ok', 's0': -4.0, 'sf': -4.0 + delta, 'sctrl': -4.0,
             'delta_flip': delta, 'delta_ctrl': 0, 'Q': int(delta > 0), 'Q_ctrl': 0, 'Q_net': int(delta > 0)}
            for delta in (-1, 0, 1)]
    rows.append({**rows[-1], 'intervention_status': 'invalid_triplet'})
    correlations = [r for r in length_correlations(rows) if r['scope'] == 'checkpoint' and r['polarity'] == 'all']
    score = [r for r in correlations if r['x'] == 'delta_flip' and r['y'] == 'sf_minus_s0']
    assert len(score) == 2
    assert all(r['n'] == 3 and r['submitted_n'] == 4 and r['coefficient'] == pytest.approx(1.0) for r in score)
    assert all(r['status'] == 'constant_input' and r['coefficient'] is None
               for r in correlations if r['x'] == 'delta_ctrl')
