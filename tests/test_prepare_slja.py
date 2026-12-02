import pytest

from legal_rl.prepare_slja import canonical_completion
from legal_rl.verifiers.legal_verifier import LegalVerifier


SOURCE = ('[事实要素]\n事实理由。状态：成立\n'
          '[规范匹配]\n规范理由。\n状态：不满足。\n'
          '[例外/抗辩审查]\n例外理由。\n状态：{}\n'
          '[最终结论]\n盗窃罪')
LABELS = ['盗窃罪', '诈骗罪']


@pytest.mark.parametrize(('source_state', 'expected'), [('保留', 'yes'), ('排除', 'no')])
def test_slja_states_keep_exception_polarity_and_reasons(source_state, expected):
    text = canonical_completion(SOURCE.format(source_state), LABELS)
    assert text.splitlines() == ['[事实要素] yes: 事实理由。', '[规范匹配] no: 规范理由。',
                                 f'[例外/抗辩审查] {expected}: 例外理由。', '[最终结论] 盗窃罪']
    result = LegalVerifier()(text, {'labels': LABELS, 'answer': '盗窃罪'})
    assert result.legal and result.format_reward == result.correctness_reward == 1


def test_slja_rejects_states_from_the_wrong_slot():
    with pytest.raises(ValueError, match='source state in exception'):
        canonical_completion(SOURCE.format('成立'), LABELS)
