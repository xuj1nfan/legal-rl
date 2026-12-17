import pytest
import torch

from legal_rl.post_train import grpo_completion_limit, group_advantages
from legal_rl.verifiers.legal_verifier import LegalVerifier, canonical_format


@pytest.mark.parametrize(('conclusion', 'legal', 'correct'), [
    ('A', True, True),
    ('B', True, False),
    ('A. 理由', False, False),
    ('X', False, False),
])
def test_format_reward_requires_a_legal_final_label(conclusion, legal, correct):
    completion = ('[事实要素] yes: 已核对事实\n[规范匹配] yes: 满足要件\n'
                  f'[例外/抗辩审查] no: 未发现例外\n[最终结论] {conclusion}')
    assert canonical_format(completion)
    result = LegalVerifier()(completion, {'labels': list('ABCD'), 'answer': 'A'})
    assert result.legal is legal
    assert result.format_reward == float(legal)
    assert result.correctness_reward == float(correct)


@pytest.mark.parametrize('reward', [0.0, 0.2, 1.0, 1.2])
def test_equal_grpo_rewards_have_exactly_zero_advantages(reward):
    result = group_advantages(torch.full((8,), reward, dtype=torch.float32))
    assert torch.equal(result, torch.zeros_like(result))


def test_mixed_grpo_rewards_keep_relative_advantages():
    result = group_advantages(torch.tensor([0.0, 0.2, 0.2, 1.2]))
    assert result[0] < result[1] == result[2] < result[3]
    assert torch.isclose(result.mean(), torch.tensor(0.0), atol=1e-7)


def test_context_cap_is_explicit_and_keeps_the_frozen_generation_ceiling():
    config = dict(max_seq_length=4096, max_new_tokens=512)
    assert grpo_completion_limit(3764, config) == 512
    config['cap_rollout_to_context'] = True
    assert grpo_completion_limit(3764, config) == 332
    assert grpo_completion_limit(3404, config) == 512
