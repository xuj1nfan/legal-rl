"""CPU intervention checks using random weights and the real HF decoder graphs."""
import json
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import (Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig,
                          Gemma4UnifiedConfig, Gemma4UnifiedForConditionalGeneration, Gemma4UnifiedTextConfig)
from transformers import (AutoModelForCausalLM, Qwen3_5Config, Qwen3_5ForCausalLM,
                          Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig)

from legal_rl.common import load_text_model, render_prompt
from legal_rl.models.architectures import adapter_for
from legal_rl.process_metrics import early_metrics, integrate, positions_for
from legal_rl.rollouts import mechanism_row


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text, add_special_tokens=False):
        return [ord(char) % 52 + 2 for char in text]


def tiny_gemma4(unified=False):
    text_class = Gemma4UnifiedTextConfig if unified else Gemma4TextConfig
    config_class = Gemma4UnifiedConfig if unified else Gemma4Config
    model_class = Gemma4UnifiedForConditionalGeneration if unified else Gemma4ForConditionalGeneration
    pattern = ['sliding_attention'] * 5 + ['full_attention']
    types = pattern if unified else pattern * 2
    kwargs = {} if unified else {'hidden_size_per_layer_input': 4, 'vocab_size_per_layer_input': 64}
    text = text_class(vocab_size=64, hidden_size=32, intermediate_size=48,
                      layer_types=types, num_hidden_layers=len(types),
                      num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=2,
                      max_position_embeddings=128, head_dim=8, global_head_dim=8, sliding_window=10,
                      num_kv_shared_layers=0 if unified else 6,
                      use_bidirectional_attention='vision' if unified else None, **kwargs)
    return model_class(config_class(text_config=text, eos_token_id=[1, 3], attn_implementation='eager'))


def tiny_qwen35():
    return Qwen3_5ForCausalLM(Qwen3_5TextConfig(
        vocab_size=64, hidden_size=24, intermediate_size=48, num_hidden_layers=3,
        layer_types=['linear_attention', 'full_attention', 'linear_attention'],
        num_attention_heads=4, num_key_value_heads=2, head_dim=6,
        linear_conv_kernel_dim=3, linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=6, linear_value_head_dim=6, attn_implementation='eager',
        rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0,
                         'partial_rotary_factor': 1.0, 'mrope_section': [1, 1, 1]}))


class InterventionIsolationTests(unittest.TestCase):
    def check_isolation(self, factory, protocol):
        torch.manual_seed(86)
        adapter = adapter_for(factory(), Tokenizer())
        # 5 prompt, 7 sampled reasoning, 3 anchor, 2 teacher-forced label tokens.
        ids = torch.randint(2, 64, (2, 17))
        block = (5, 12, protocol)
        base = adapter.answer_logits(ids, 3, block=block)
        full = adapter.answer_logits(ids, 3)
        maximum = full_maximum = 0.0
        for _ in range(5):
            changed = ids.clone()
            changed[:, 5:12] = torch.randint(2, 64, (2, 7))
            blocked_ids, kwargs = adapter.blocked_inputs(changed, *block)
            self.assertEqual(blocked_ids.shape, ids.shape)
            if 'layer_types' in adapter.pathway_metadata(protocol) and protocol == 'masked':
                masks = kwargs['attention_mask']
                for mask in masks.values():
                    self.assertEqual(tuple(mask.shape), (1, 1, 17, 17))
                    self.assertTrue(torch.isneginf(mask[..., 12:, 5:12]).all())
                self.assertTrue((masks['full_attention'][..., 12:, :5] == 0).all())
                distance = torch.arange(17)[:, None] - torch.arange(17)[None, :]
                torch.testing.assert_close(masks['sliding_attention'].isfinite()[0, 0],
                                           masks['full_attention'].isfinite()[0, 0] & (distance < 10))
            if protocol == 'replay':
                self.assertTrue(torch.equal(kwargs['position_ids'][0], torch.arange(ids.shape[1])))
                self.assertTrue((kwargs['attention_mask'][:, 5:12] == 0).all())
            maximum = max(maximum, (base - adapter.answer_logits(changed, 3, block=block)).abs().max().item())
            full_maximum = max(full_maximum, (full - adapter.answer_logits(changed, 3)).abs().max().item())
        changed_prompt = ids.clone()
        changed_prompt[:, :5] = torch.randint(2, 64, (2, 5))
        prompt_maximum = (base - adapter.answer_logits(changed_prompt, 3, block=block)).abs().max().item()
        self.assertEqual(maximum, 0.0)
        self.assertGreater(full_maximum, 0.0)
        self.assertGreater(prompt_maximum, 0.0)
        print(json.dumps({**adapter.pathway_metadata(protocol),
                          'blocked_reasoning_logit_max_abs_error': maximum,
                          'full_reasoning_logit_max_abs_change': full_maximum,
                          'blocked_prompt_logit_max_abs_change': prompt_maximum,
                          'query_count': 3, 'perturbations': 5}))

    def test_gemma4_masked(self):
        self.check_isolation(tiny_gemma4, 'masked')

    def test_gemma4_unified_masked(self):
        self.check_isolation(lambda: tiny_gemma4(unified=True), 'masked')

    def test_gemma4_native_masks_and_text_loading_match(self):
        for unified in (False, True):
            with self.subTest(unified=unified):
                conditional = tiny_gemma4(unified).eval()
                with tempfile.TemporaryDirectory() as directory:
                    conditional.save_pretrained(directory)
                    native = load_text_model(directory, torch.float32, 'eager').eval()
                self.assertEqual(native.generation_config.eos_token_id, [1, 3])
                adapter = adapter_for(native, Tokenizer())
                ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]])
                full = adapter.answer_logits(ids, 3)
                native_window = adapter.answer_logits(ids, 3, block=(4, 4, 'masked'))
                torch.testing.assert_close(full, native_window, atol=0, rtol=0)
                torch.testing.assert_close(full, adapter_for(conditional, Tokenizer()).answer_logits(ids, 3),
                                           atol=0, rtol=0)
                self.assertTrue(torch.equal(native.generate(ids, max_new_tokens=2, do_sample=False,
                                                             attention_mask=torch.ones_like(ids)),
                                            conditional.generate(ids, max_new_tokens=2, do_sample=False,
                                                                 attention_mask=torch.ones_like(ids))))

    def test_prompt_disables_native_thinking(self):
        class ChatTokenizer:
            chat_template = 'uses enable_thinking'

            def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
                if enable_thinking or not add_generation_prompt or tokenize:
                    raise AssertionError('Prompt rendering must disable native thinking')
                return messages[0]['content'] + '<|channel>thought\n<channel|>'

        self.assertEqual(render_prompt('[事实要素]', ChatTokenizer()),
                         '[事实要素]<|channel>thought\n<channel|>')

    def test_qwen35_replay(self):
        self.check_isolation(tiny_qwen35, 'replay')
        adapter = adapter_for(tiny_qwen35(), Tokenizer())
        with self.assertRaisesRegex(ValueError, 'CCR-replay'):
            adapter.pathway_metadata('masked')

    def test_qwen35_text_weights_load_from_multimodal_checkpoint(self):
        config = Qwen3_5Config(text_config=tiny_qwen35().config.to_dict(), vision_config={
            'depth': 1, 'hidden_size': 16, 'num_heads': 2, 'intermediate_size': 32,
            'out_hidden_size': 24, 'num_position_embeddings': 16})
        multimodal = Qwen3_5ForConditionalGeneration(config)
        with tempfile.TemporaryDirectory() as root:
            multimodal.save_pretrained(root)
            text, loading = AutoModelForCausalLM.from_pretrained(
                root, attn_implementation='eager', output_loading_info=True)
        self.assertIsInstance(text, Qwen3_5ForCausalLM)
        self.assertFalse(loading['missing_keys'])
        source = multimodal.model.language_model.state_dict()
        self.assertEqual(source.keys(), text.model.state_dict().keys())
        for key, weight in text.model.state_dict().items():
            self.assertTrue(torch.equal(weight, source[key]), key)
        self.assertEqual(adapter_for(text, Tokenizer()).default_protocol, 'replay')

    def test_anchored_readout_reuses_full_start_even_with_illegal_answer(self):
        adapter = adapter_for(tiny_gemma4(), Tokenizer())
        item = dict(labels=list('ABCD'), answer='B')
        settings = dict(eci_start='anchored', ccr_protocol='CCR-masked', length_norm=False,
                        CCR_temperature=1.5, measure_points=11)
        for prediction in (None, 'B'):
            trajectory = adapter.trajectory([10, 11], [2, 3, 4, 5], '', item['labels'])
            trajectory.update(prediction=prediction, trajectory_len=4,
                              completion='理由\n[最终结论] ' + (prediction or '非法'))
            with patch.object(adapter, '_candidate_scores', return_value=torch.tensor([0., 0., -1., -2.])) as score:
                result = mechanism_row(adapter, item, trajectory, settings)
            start = [10, 11] + adapter.anchor_ids
            self.assertEqual(sum(call.args[0] == start for call in score.call_args_list), 1)
            self.assertEqual(result['p0'], result['CCR_curve'][0]['p_full'])
            self.assertEqual(result['p0'], result['CCR_curve'][0]['p_blocked'])
            self.assertEqual(result['start_prediction'], 'A')
            self.assertFalse(result['start_correct'])
            self.assertTrue(result['top1_tied'])
            self.assertEqual(result['eci'], 1 if prediction else None)
            self.assertEqual(result['ccr_status'], 'ok')
            self.assertEqual(len(result['sampled_token_positions']), 11)
            self.assertEqual([node['t'] for node in result['CCR_curve']], list(range(5)))
            self.assertEqual(result['delta_gold_end'], 0)
        trajectory.update(prediction=None, trajectory_len=0, completion='输出缺失结论')
        with patch.object(adapter, '_candidate_scores', return_value=torch.zeros(4)):
            result = mechanism_row(adapter, item, trajectory, settings)
        self.assertEqual(result['p0'], [0.25] * 4)
        self.assertIsNone(result['eci'])
        self.assertEqual(result['ccr_status'], 'missing_final_marker')
        self.assertEqual(result['CCR_curve'], [])

    def test_tie_and_real_token_gaps(self):
        scores = torch.tensor([-1., -3., -1.])
        tied = early_metrics(scores, 2)
        self.assertEqual((tied['eci'], tied['early_rank'], tied['margin_0']), (1, 1, 0))
        self.assertTrue(tied['is_tie'])
        self.assertEqual(early_metrics(scores, 1)['early_rank'], 3)
        self.assertEqual(positions_for(20, {'facts': 2, 'rule': 11}, 'slots'), [0, 2, 11, 20])
        self.assertEqual(integrate([{'t': 0, 'd': 0}, {'t': 2, 'd': 1}, {'t': 5, 'd': 1}]), 4)


if __name__ == '__main__':
    unittest.main()
