from subprocess import TimeoutExpired

import pytest

from legal_rl.prepare_slja import canonical_completion
from legal_rl.training_data import load_training_rows
from scripts import run_qwen_dpo as launcher
from scripts.run_qwen_dpo import lexeval_preferences, validate_alignment, write_rows


def example(question):
    labels = list('ABCD')
    chosen = ('[事实要素] 查明事实。状态：成立\n'
              '[规范匹配] 核对要件。状态：满足\n'
              '[例外/抗辩审查] 核对例外。状态：排除\n'
              '[最终结论] A')
    fields = dict(question_id=question, task_type='legal_mcqa', sample_id=question, labels=labels, answer='A')
    sft = dict(fields, case_id=f'repaired-{question}', prompt=f'canonical {question}', split='train',
               response=canonical_completion(chosen, labels), meta={'subset': '1_2'})
    raw = dict(fields, prompt='old prompt', chosen=chosen, rejected=chosen[:-1] + 'B',
               meta={'negative_type': 'anti_relay', 'negative_source': 'conclusion_replacement'})
    return sft, raw


def test_lexeval_preference_view_uses_frozen_sft_order_prompt_and_case(tmp_path):
    first, raw_first = example('one')
    second, raw_second = example('two')
    raw_second['rejected'] = raw_second['chosen'].replace('核对例外。状态：排除', '误用例外。状态：保留')
    raw_second['meta'] = dict(negative_type='shortcut', negative_source='exception_shortcut')
    pairs = lexeval_preferences([second, first], [raw_first, raw_second])
    validate_alignment([second, first], pairs)

    path = tmp_path / 'dpo.jsonl'
    write_rows(path, pairs)
    loaded, _ = load_training_rows(path, 'dpo', {})
    assert [row['question_id'] for row in loaded] == ['two', 'one']
    assert loaded[0]['prompt'] == second['prompt']
    assert loaded[0]['case_id'] == second['case_id']
    assert loaded[0]['chosen'] == second['response']
    assert loaded[0]['meta'] == {'subset': '1_2', 'negative_type': 'shortcut', 'negative_source': 'exception_shortcut'}
    assert 'response' not in loaded[0]


def test_lexeval_rejects_extra_changes_in_conclusion_replacement():
    sft, raw = example('one')
    raw['rejected'] = raw['rejected'].replace('核对要件。', '改写要件。')
    with pytest.raises(ValueError, match='invalid LexEval preference pair'):
        lexeval_preferences([sft], [raw])


def test_monitor_waits_for_sft_and_all_selected_gpus(tmp_path, monkeypatch, capsys):
    progress = tmp_path / 'pipeline.json'
    stages = iter(['{"stage":"checkpoint_evaluation"}', '{"stage":"complete"}',
                   '{"stage":"complete"}', '{"stage":"complete"}'])
    gpus = ('0', '1', '2', '3')
    gpu_checks = []
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        progress.write_text(next(stages))

    def gpu_usage(selected, *, idle_memory_mib):
        assert progress.read_text() == '{"stage":"complete"}'
        assert selected == gpus
        assert idle_memory_mib == 3
        gpu_checks.append(selected)
        if len(gpu_checks) == 1:
            raise TimeoutExpired('nvidia-smi', 10)
        return ['3 (120 MiB, 0%)'] if len(gpu_checks) == 2 else []

    monkeypatch.setattr(launcher.time, 'sleep', sleep)
    monkeypatch.setattr(launcher, 'gpu_usage', gpu_usage)
    launcher.wait_for_sft(progress, gpus)

    assert sleeps == [5] * 4
    assert len(gpu_checks) == 3
    assert capsys.readouterr().out.splitlines()[-1].endswith('idle. Starting DPO.')
