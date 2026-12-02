import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM
from unittest.mock import patch
import numpy as np
from legal_rl.diagnose import node_prefixes, ccr_endpoint_legacy, reasoning_mask, fit_probes, diagnose_row, NODES
from legal_rl.prepare import prepare_rows
from legal_rl.models.architectures import adapter_for
from legal_rl.splits import split_questions, validate_disjoint
from legal_rl.analyze import aggregate_flips, correlations
from legal_rl.common import seed_all
from legal_rl import train, diagnose, alignment, intervene, analyze, prepare
from tokenizers import Tokenizer as FastTokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast
from legal_rl.train import sampled_tokens, token_logprob
from legal_rl.common import (parse, flip_prefix, validate_structure, final_parts, final_prefix,
                             label_logprobs, tokenized_boundaries, prompt, write_jsonl, read_jsonl)


class Batch(dict):
    def __getattr__(self, key): return self[key]
    def to(self, device): return Batch({k: v.to(device) for k, v in self.items()})


class Tokenizer:
    pad_token_id = 0
    def __call__(self, text, **kwargs):
        return Batch(input_ids=torch.tensor([[1, 2]]), attention_mask=torch.tensor([[1, 1]]))


class Tests(unittest.TestCase):
    def test_training_samples_have_consistent_likelihood(self):
        torch.manual_seed(5)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=17, n_positions=32, n_embd=16, n_layer=1, n_head=2, eos_token_id=3, pad_token_id=0, bos_token_id=1)).eval()
        pre, samples = sampled_tokens(model, Tokenizer(), 'x', 3, 4, .8)
        self.assertEqual(len(samples), 3)
        for ids in samples:
            lp = token_logprob(model, pre, ids, .8)
            self.assertEqual(len(lp), len(ids))
            self.assertTrue(torch.isfinite(lp).all())
            self.assertTrue(torch.equal(lp.detach(), token_logprob(model, pre, ids, .8).detach()))

    def test_sampling_disables_model_default_filters(self):
        model = GPT2LMHeadModel(GPT2Config(vocab_size=17, n_positions=32, n_embd=16, n_layer=1, n_head=2, eos_token_id=3, pad_token_id=0)).eval()
        model.generation_config.top_p = .8; model.generation_config.top_k = 20
        model.generation_config.transformers_version = '4.51.0'
        original_prepare = model._prepare_generation_config
        seen = []
        def inspect_config(*args, **kwargs):
            config, rest = original_prepare(*args, **kwargs)
            seen.append(config)
            return config, rest
        with patch.object(model, '_prepare_generation_config', side_effect=inspect_config):
            sampled_tokens(model, Tokenizer(), 'x', 2, 2, .8)
        self.assertEqual(seen[0].top_p, 1.0); self.assertEqual(seen[0].top_k, 0)
        self.assertEqual(model.generation_config.top_p, .8)

    def test_sampling_disables_model_defaults_through_peft(self):
        from peft import LoraConfig, get_peft_model
        base = GPT2LMHeadModel(GPT2Config(vocab_size=17, n_positions=32, n_embd=16, n_layer=1, n_head=2, eos_token_id=3, pad_token_id=0)).eval()
        base.generation_config.top_p = .8; base.generation_config.top_k = 20
        base.generation_config.transformers_version = '4.51.0'
        model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=['c_attn'], task_type='CAUSAL_LM')).eval()
        seen = []; original = base._prepare_generation_config
        def capture(*args, **kwargs):
            config, rest = original(*args, **kwargs); seen.append(config); return config, rest
        with patch.object(base, '_prepare_generation_config', side_effect=capture):
            sampled_tokens(model, Tokenizer(), 'x', 2, 2, .8)
        self.assertEqual(seen[0].top_p, 1.0); self.assertEqual(seen[0].top_k, 0)

    def test_split_keeps_questions_and_cases_together(self):
        rows = [{'question_id': 'q1', 'case_id': 'case-q1', 'sample_id': 'q1-a'},
                {'question_id': 'q1', 'sample_id': 'q1-b'},
                {'question_id': 'q2', 'sample_id': 'q2-a', 'case_id': 'case-q1'},
                *[{'question_id': f'q{i}', 'sample_id': f'q{i}-a'} for i in range(3, 17)]]
        splits = split_questions(rows, (.4, .2, .2, .2), 42)
        case_splits = {name for name, group in splits.items()
                       if any(row.get('question_id') in ('q1', 'q2') for row in group)}
        self.assertEqual(len(case_splits), 1)
        self.assertTrue(all(row['case_id'] == 'case-q1' for row in splits[case_splits.pop()]
                            if row['question_id'] in ('q1', 'q2')))
        with self.assertRaisesRegex(ValueError, 'occurs in both'):
            validate_disjoint({'train': [rows[0]], 'test': [rows[1]]})

    def test_no_cuda_seed_access(self):
        with patch('torch.cuda.is_available', side_effect=AssertionError('CUDA queried')):
            seed_all(1)

    def test_probe_nodes_exclude_final_marker(self):
        nodes = node_prefixes('prompt', '[facts] yes: a\n[rule] no: b\n[exception] yes: c\n[final] A')
        self.assertEqual(tuple(nodes), NODES)
        self.assertTrue(all('[final]' not in text for text in nodes.values()))
        self.assertTrue(nodes['exception'].endswith('c\n'))
        with self.assertRaises(ValueError): node_prefixes('p', '[facts] yes: a\n[final] A')

    def test_ccr_real_cpu_attention_ablation(self):
        class CharTokenizer:
            def encode(self, text, **kwargs): return [ord(c)%30+1 for c in text]
        model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                 num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                 max_position_embeddings=128, attn_implementation='eager')).eval()
        value = ccr_endpoint_legacy(model, CharTokenizer(), 'input', '[facts] yes: x\n[final] A')
        self.assertTrue(np.isfinite(value)); self.assertGreaterEqual(value, 0)
        mask = reasoning_mask(10, 3, 7, torch.float32, 'cpu')[0, 0]
        self.assertTrue((mask[7:, 3:7] < -1e20).all())
        self.assertTrue((mask[7:, :3] == 0).all())
        self.assertEqual(mask[8, 9], torch.finfo(torch.float32).min)

    def test_historical_endpoint_uses_full_vocabulary(self):
        full = torch.tensor([[12., 8., -10., -11., 4.], [1., 5., 4., 0., 3.]])
        blocked = torch.tensor([[8., 12., 7., -12., 3.], [1., 4., 5., 7., 3.]])
        lp, lq = full.log_softmax(-1), blocked.log_softmax(-1)
        with patch.object(diagnose, 'endpoint_logits', return_value=(full, blocked)):
            actual = ccr_endpoint_legacy(None, None, '', '')
        self.assertAlmostEqual(actual, (lp.exp() * (lp-lq)).sum(-1).mean().item(), places=7)

    def test_probes_are_per_node_and_selected_layer(self):
        rows, vectors = [], []
        for i in range(80):
            label = 'A' if i%2 == 0 else 'B'
            rows.append(dict(id=str(i), task='nli', labels=['A', 'B'], prediction=label, answer='A'))
            vectors.append({node: np.array([[0., 0.], [(-1 if label == 'A' else 1)*5., i%3]]) for node in NODES})
        priors = [dict(question_id='prior-a', task_type='nli', answer='A'),
                  dict(question_id='prior-a', id='prior-a-other-trajectory', task_type='nli', answer='A'),
                  dict(question_id='prior-b', task_type='nli', answer='A'),
                  dict(id='prior-c', task='nli', answer='B')]
        bundle = fit_probes(rows, vectors, prior_rows=priors)
        task = bundle['tasks']['nli']
        self.assertEqual(task['priors'], {'A': 2/3, 'B': 1/3})
        self.assertEqual(task['layer'], 1)
        self.assertEqual(len({id(p) for p in task['probes'].values()}), len(NODES))
        diagnosed = diagnose_row({**rows[1], 'ECI': 0, 'CCR_AUC': 0.2}, vectors[1], task)
        self.assertIn('gold_confidence', diagnosed)
        self.assertLess(diagnosed['gold_confidence']['start'], diagnosed['probe_confidence']['start'])
        self.assertEqual((diagnosed['ECI'], diagnosed['CCR_AUC']), (0, 0.2))

    def test_prepare_wrong_seed_and_aggregate_denominator(self):
        seed = dict(id='x', task='nli', ECI=0, CCR_AUC=.1, correct=False, diagnostic_status='ok',
                    completion='[facts] yes: x\n[rule] no: y\n[exception] yes: z\n[final] B', bottleneck='rule')
        prepared = prepare_rows([seed], ccr_threshold=.01)[0]
        self.assertTrue(prepared['branch_prefix'].endswith('[rule]'))
        rows = [dict(seed, intervention_status='ok', C=.6, E=0., Q=1.),
                dict(seed, intervention_status='ok', C=0., E=.8, Q=0.),
                dict(seed, intervention_status='not_flippable')]
        result = aggregate_flips(rows)[0]
        self.assertEqual(result['valid_trajectories'], 2)
        self.assertAlmostEqual(result['C'], .3); self.assertAlmostEqual(result['E'], .4)

    def test_training_budget_and_update_on_cpu(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); checkpoint = root/'model'; output = root/'output'
            backend = FastTokenizer(WordLevel({'[UNK]': 0, '[PAD]': 1, '[EOS]': 2, '[final]': 3, 'A': 4, 'B': 5}, unk_token='[UNK]'))
            backend.pre_tokenizer = WhitespaceSplit()
            tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]', pad_token='[PAD]', eos_token='[EOS]')
            tok.save_pretrained(checkpoint)
            model = LlamaForCausalLM(LlamaConfig(vocab_size=6, hidden_size=16, intermediate_size=32,
                     num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=512))
            model.save_pretrained(checkpoint)
            data = root/'data.jsonl'
            data.write_text(json.dumps(dict(id='x', task='nli', text='x', labels=['A', 'B'], answer='A'))+'\n')
            def samples(model, tok, prefix, n, max_tokens, temperature):
                self.assertEqual(model.device.type, 'cpu')
                self.assertEqual(max_tokens, 2)
                return tok(prefix, return_tensors='pt').input_ids, [torch.tensor([3, 4]), torch.tensor([3, 5])]
            argv = ['train', '--model', str(checkpoint), '--data', str(data), '--output', str(output),
                    '--group-size', '2', '--steps', '5', '--token-budget', '4', '--update-budget', '2', '--allow-unstructured-reward']
            with patch.object(sys, 'argv', argv), patch.object(train, 'sampled_tokens', samples): train.main()
            summary = json.loads((output/'summary.json').read_text())
            self.assertEqual(summary['generated_tokens'], 4)
            self.assertEqual(summary['sampled_groups'], 1)
            self.assertEqual(summary['optimizer_updates'], 1)
            log = json.loads((output/'train.jsonl').read_text())
            self.assertEqual(log['rewards'], [1., 0.]); self.assertFalse(log['zero_variance'])

    def test_offline_artifacts_rejected_before_model_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'flips.jsonl'
            path.write_text(json.dumps(dict(id='x', offline_intervention=True))+'\n')
            argv = ['train', '--model', 'unused', '--data', str(path), '--output', directory]
            with patch.object(sys, 'argv', argv), patch.object(train, 'load_model') as loader:
                with self.assertRaises(SystemExit): train.main()
                loader.assert_not_called()

    def test_probe_question_overlap_rejected_before_model_loading(self):
        import pickle
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'rows.jsonl'; probe = Path(directory)/'probe.pkl'
            path.write_text(json.dumps(dict(id='x'))+'\n')
            with probe.open('wb') as f: pickle.dump(dict(version=diagnose.PROBE_VERSION, fit_ids=['x']), f)
            argv = ['diagnose', '--model', 'unused', '--rollouts', str(path), '--probe', str(probe), '--output', str(path)]
            with patch.object(sys, 'argv', argv), patch.object(diagnose, 'load_model') as loader:
                with self.assertRaises(SystemExit): diagnose.main()
                loader.assert_not_called()

    def test_parse_and_flip(self):
        text = '[facts] yes: a\n[rule] no: b\n[final] A'
        self.assertEqual(parse(text, ['A', 'B'])[1], 'A')
        self.assertEqual(flip_prefix('p', text, 'rule'), 'p[facts] yes: a\n[rule] yes:')

    def test_selection_missing_q(self):
        with tempfile.TemporaryDirectory() as d:
            source, output = Path(d)/'in', Path(d)/'out'
            source.write_text(json.dumps({'id': 'a', 'ECI': 0, 'CCR_AUC': .1, 'U': .5, 'Q': None})+'\n')
            subprocess.run([sys.executable, '-m', 'legal_rl.analyze', 'select', '--data', str(source), '--output', str(output), '--count', '1', '--ccr-threshold', '.01'], check=True)
            self.assertEqual(json.loads(output.read_text())['id'], 'a')




COMPLETE = '[facts] yes: a\n[rule] no: b\n[exception] no: c\n[final] A'


def tiny_model(vocab=32):
    return LlamaForCausalLM(LlamaConfig(vocab_size=vocab, hidden_size=16, intermediate_size=32,
               num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
               max_position_embeddings=512, attn_implementation='eager')).eval()


class TrainingTokenizer(Tokenizer):
    chat_template = None
    def __init__(self, completions): self.completions = completions
    def decode(self, ids, **kwargs): return self.completions[int(ids[-1])-4]
    def save_pretrained(self, path): pass


class FeatureTests(unittest.TestCase):
    def run_training(self, rows, completions, method='standard', extra=()):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); data = root/'data.jsonl'; output = root/'output'
            write_jsonl(data, rows)
            tok = TrainingTokenizer(completions)
            def samples(model, tokenizer, prefix, n, max_tokens, temperature):
                return torch.tensor([[1, 2]]), [torch.tensor([3, 4]), torch.tensor([3, 5])]
            argv = ['train', '--model', 'tiny', '--data', str(data), '--output', str(output),
                    '--steps', '1', '--group-size', '2', '--method', method, *extra]
            with patch.object(sys, 'argv', argv), patch.object(train, 'load_model', return_value=(tiny_model(), tok)), \
                 patch.object(train, 'get_peft_model', side_effect=lambda model, _: model), \
                 patch.object(train, 'sampled_tokens', side_effect=samples):
                train.main()
            return read_jsonl(output/'train.jsonl')[0]

    def row(self, **kwargs):
        return dict(id='x', task='nli', text='x', labels=['A', 'B'], answer='A', **kwargs)

    def test_structure_and_diagnostic_use_identical_rules(self):
        self.assertTrue(validate_structure(COMPLETE))
        for malformed in ('[final] A', COMPLETE.replace('[rule] no:', '[rule] maybe:'),
                          COMPLETE.replace('[facts]', '[exception]'),
                          COMPLETE + '\n[facts] yes: duplicate',
                          COMPLETE.replace('[rule]', '[facts] yes: extra\n[rule]')):
            self.assertFalse(validate_structure(malformed))
            with self.assertRaises(ValueError): node_prefixes('p', malformed)

    def test_default_reward_rejects_shortcut_and_logs_format(self):
        log = self.run_training([self.row()], ['[final] A', COMPLETE])
        self.assertEqual(log['rewards'], [0., 1.])
        self.assertEqual(log['format_valid_rate'], .5)
        self.assertEqual(log['optimizer_updates'], 1)

    def test_reward_gate_can_be_explicitly_disabled(self):
        log = self.run_training([self.row()], ['[final] A', COMPLETE], extra=['--allow-unstructured-reward'])
        self.assertEqual(log['rewards'], [1., 1.]); self.assertTrue(log['zero_variance'])
        self.assertEqual(log['format_valid_rate'], .5)

    def test_branch_invalid_is_filtered_and_shared_prefix_is_validated(self):
        seed = self.row(diagnostic_status='ok', completion=COMPLETE, bottleneck='exception')
        invalid = dict(seed, id='invalid', diagnostic_status='missing_final')
        log = self.run_training([invalid, seed], [' no: c\n[final] A', ' yes: d\n[final] B'], method='branch')
        self.assertEqual(log['id'], 'x'); self.assertTrue(log['branched'])
        self.assertEqual(log['format_valid_rate'], 1.); self.assertEqual(log['rewards'], [1., 0.])

    def test_alignment_cli_aggregates_gradients_and_learnalign_can_train(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = root/'in'; valid = root/'valid'; result = root/'aligned'
            rows = [self.row(sample=0, correct=False, completion='bad', U=.5),
                    self.row(sample=1, correct=True, completion='g1', U=.5),
                    self.row(sample=2, correct=True, completion='g2', U=.5),
                    dict(self.row(sample=0, correct=False, completion='bad', U=.8), id='wrong')]
            write_jsonl(source, rows); write_jsonl(valid, [dict(rows[1], id='valid', completion='ref')])
            def fake_gradient(model, tok, row, params):
                self.assertTrue(row['correct'])
                return torch.tensor([0., 1.]) if row['completion'] == 'g2' else torch.tensor([1., 0.])
            argv = ['alignment', '--model', 'tiny', '--data', str(source), '--validation', str(valid), '--output', str(result)]
            with patch.object(sys, 'argv', argv), patch.object(alignment, 'load_model', return_value=(tiny_model(), None)), \
                 patch.object(alignment, 'get_peft_model', side_effect=lambda model, _: model), \
                 patch.object(alignment, 'gradient', side_effect=fake_gradient): alignment.main()
            aligned = read_jsonl(result)
            self.assertEqual(len(aligned), 2)
            self.assertAlmostEqual(aligned[0]['alignment'], 2**-.5, places=6)
            self.assertEqual(aligned[0]['alignment_status'], 'ok')
            self.assertEqual(aligned[0]['alignment_correct_rollouts'], 2)
            self.assertIsNone(aligned[1]['alignment'])
            self.assertEqual(aligned[1]['alignment_status'], 'no_correct_rollout')
            log = self.run_training(aligned, [COMPLETE, COMPLETE.replace('[final] A', '[final] B')], method='learnalign')
            self.assertEqual(log['id'], 'x'); self.assertEqual(log['optimizer_updates'], 1)
            selected = root/'selected'
            argv = ['analyze', 'select', '--data', str(result), '--output', str(selected), '--count', '2', '--method', 'conventional']
            with patch.object(sys, 'argv', argv): analyze.main()
            self.assertEqual([r['id'] for r in read_jsonl(selected)], ['x'])

    def test_alignment_requires_usable_validation(self):
        with self.assertRaisesRegex(ValueError, 'no usable correct'):
            alignment.align_questions(tiny_model(), None, [], [self.row(correct=False)])

    def test_alignment_grouping_cannot_hide_offline_provenance(self):
        rows = [self.row(correct=True), self.row(correct=True, offline_intervention=True)]
        with self.assertRaisesRegex(ValueError, 'Offline intervention artifacts'):
            alignment.question_groups(rows)

    def test_prepare_drop_invalid_and_cli_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            data, out = Path(directory)/'data', Path(directory)/'out'
            seed = self.row(diagnostic_status='ok', ECI=0, CCR_AUC=.1, completion=COMPLETE, bottleneck='rule')
            write_jsonl(data, [seed, dict(seed, id='bad', diagnostic_status='invalid')])
            argv = ['prepare', '--data', str(data), '--output', str(out), '--drop-invalid', '--ccr-threshold', '.01']
            from io import StringIO
            with patch.object(sys, 'argv', argv), patch('sys.stdout', new_callable=StringIO) as captured: prepare.main()
            self.assertEqual([r['id'] for r in read_jsonl(out)], ['x'])
            stats = json.loads(captured.getvalue())
            self.assertEqual(stats['total_questions'], 2); self.assertEqual(stats['valid_diagnostics'], 1)
            self.assertEqual(stats['quadrants'], {'discovery': 1})

    def test_prompt_distinguishes_tasks_and_preserves_protocol(self):
        tok = TrainingTokenizer([])
        nli = prompt(self.row(), tok)
        charge = prompt(dict(self.row(), task='charge'), tok)
        self.assertIn('封闭前提', nli); self.assertIn('反例', nli)
        self.assertIn('单被告', charge); self.assertIn('抗辩', charge)
        self.assertIn('恰好一个空格', nli)
        for slot in ('事实要素', '规范匹配', '例外/抗辩审查', '最终结论'):
            self.assertIn(f'[{slot}]', nli); self.assertIn(f'[{slot}]', charge)

    def test_unknown_flip_and_metadata_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            data, out = Path(directory)/'data', Path(directory)/'out'
            write_jsonl(data, [self.row(completion=COMPLETE.replace('[exception] no', '[exception] unknown'))])
            for option, expected in [('skip', None), ('yes', 'yes'), ('no', 'no')]:
                argv = ['intervene', '--model', 'tiny', '--data', str(data), '--output', str(out), '--slot', 'exception', '--flip-unknown', option]
                with patch.object(sys, 'argv', argv), patch.object(intervene, 'load_model', return_value=(None, TrainingTokenizer([]))), \
                     patch.object(intervene, 'generate', return_value=[' 新理由\n[final]\nB']) as generator, \
                     patch.object(intervene, 'label_logprobs', side_effect=[torch.tensor([-1., -2.]), torch.tensor([-3., -1.])]) as scorer:
                    intervene.main()
                row = read_jsonl(out)[0]
                self.assertTrue(row['offline_intervention'])
                self.assertEqual(row['original_slot_state'], 'unknown')
                self.assertEqual(row['flipped_slot_state'], expected)
                if option == 'skip':
                    self.assertEqual(row['intervention_status'], 'not_flippable'); generator.assert_not_called()
                else:
                    self.assertEqual(row['intervention_status'], 'ok')
                    self.assertEqual(row['flipped_slot_reason'], '新理由')
                    self.assertEqual(row['score_before'], -1.)
                    self.assertAlmostEqual(row['norm_score_before'], float(torch.tensor([-1., -2.]).log_softmax(0)[0]))
                    self.assertTrue(all(call.kwargs['normalize'] is False for call in scorer.call_args_list))
                # Even skipped interventions remain forbidden when reward gate is disabled.
                argv = ['train', '--model', 'unused', '--data', str(out), '--output', directory, '--allow-unstructured-reward']
                with patch.object(sys, 'argv', argv), patch.object(train, 'load_model') as loader:
                    with self.assertRaises(SystemExit): train.main()
                    loader.assert_not_called()
        self.assertIn('[exception] yes:', flip_prefix('', COMPLETE, 'exception'))
        self.assertIn('[exception] no:', flip_prefix('', COMPLETE.replace('[exception] no', '[exception] yes'), 'exception'))


class BoundaryTests(unittest.TestCase):
    def test_fixed_verbalizer_eos_and_candidate_sequence_scores(self):
        vocabulary = {'[UNK]': 0, 'p': 1, 'r': 2, '[最终结论]': 3, 'A': 4, 'B': 5, 'C': 6, '[EOS]': 7}
        backend = FastTokenizer(WordLevel(vocabulary, unk_token='[UNK]'))
        backend.pre_tokenizer = WhitespaceSplit()
        tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]', eos_token='[EOS]', pad_token='[EOS]')
        model = tiny_model()
        adapter = adapter_for(model, tok)
        labels = ['A', 'A B', 'C']
        with self.assertWarns(UserWarning):
            encoding = adapter.encode_candidates(labels)
        self.assertEqual(encoding.token_ids, [[4, 7], [4, 5, 7], [6, 7]])
        self.assertEqual(encoding.lengths, [2, 3, 2])
        self.assertTrue(encoding.terminated_with_eos)
        for norm in (False, True):
            raw = []
            with torch.no_grad():
                for target in encoding.token_ids:
                    inputs = torch.tensor([[1, 2, 3, *target[:-1]]])
                    logits = model(inputs, use_cache=False).logits[0, -len(target):].float().log_softmax(-1)
                    tokens = logits.gather(-1, torch.tensor(target)[:, None]).double()
                    raw.append(tokens.mean() if norm else tokens.sum())
            expected = (torch.stack(raw) / 1.5).softmax(0)
            actual = adapter.score_candidates([[0, 1, 2, 3, 0]], [[0, 1, 1, 1, 0]], encoding, length_norm=norm)
            torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
        with self.assertRaises(ValueError):
            adapter.encode_candidates(['A', 'A'])

    def test_newline_answer_parsing_and_preserved_separator(self):
        for separator in (' ', '\n', '\n\n  ', ''):
            text = COMPLETE.replace('[final] A', '[final]' + separator + 'A')
            self.assertEqual(parse(text, ['A', 'B'])[1], 'A')
            self.assertEqual(final_parts(text)[2], 'A')
            self.assertTrue(final_prefix('p', text).endswith('[final]' + separator))
        with self.assertRaises(ValueError): final_parts('[final]\n  ')

    def test_ccr_full_sequence_offsets_and_slow_fallback(self):
        backend = FastTokenizer(WordLevel({'[UNK]': 0, 'p': 1, 'r': 2, '[final]': 3, 'A': 4}, unk_token='[UNK]'))
        backend.pre_tokenizer = WhitespaceSplit()
        fast = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]')
        class Slow:
            def __call__(self, *args, **kwargs): raise NotImplementedError('slow tokenizer')
            def encode(self, text, **kwargs): return fast.encode(text, **kwargs)
        model = tiny_model()
        for tok in (fast, Slow()):
            for separator in (' ', '\n', '\n\n'):
                with patch.object(model, 'forward', wraps=model.forward) as forward:
                    value = ccr_endpoint_legacy(model, tok, 'p ', 'r\n[final]' + separator + 'A')
                self.assertTrue(np.isfinite(value)); self.assertGreaterEqual(value, 0)
                expected = fast.encode('p r\n[final]' + separator + 'A', add_special_tokens=False)
                for call in forward.call_args_list:
                    self.assertEqual(call.args[0].tolist()[0], expected)
                blocked = forward.call_args_list[1].kwargs['attention_mask'][0, 0]
                self.assertTrue((blocked[2:, 1:2] < -1e20).all())
                self.assertTrue((blocked[2:, :1] == 0).all())

    def test_label_scoring_retains_cross_boundary_token_merges(self):
        backend = FastTokenizer(WordLevel({'[UNK]': 0, 'p': 1, 'pre': 2, 'prefix': 3, 'fix': 4}, unk_token='[UNK]'))
        backend.pre_tokenizer = WhitespaceSplit()
        fast = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]')
        class Slow:
            def encode(self, text, **kwargs): return fast.encode(text, **kwargs)
        model = tiny_model()
        for tok in (fast, Slow()):
            ids, positions = tokenized_boundaries(tok, 'p prefix', {'answer': len('p pre')})
            self.assertEqual(ids, [1, 3]); self.assertEqual(positions['answer'], (1, 2))
            with torch.no_grad(): expected = model(torch.tensor([[1, 3]])).logits[0, 0].float().log_softmax(0)[3]
            result = label_logprobs(model, tok, 'p pre', ['fix'], normalize=False)
            self.assertAlmostEqual(result[0].item(), expected.item(), places=6)

    def test_normalized_scores_do_not_replace_raw_likelihoods(self):
        backend = FastTokenizer(WordLevel({'[UNK]': 0, '[final]': 1, 'A': 2, 'B': 3}, unk_token='[UNK]'))
        backend.pre_tokenizer = WhitespaceSplit()
        tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]')
        model = tiny_model()
        raw = label_logprobs(model, tok, '[final] ', ['A', 'B'], normalize=False)
        norm = label_logprobs(model, tok, '[final] ', ['A', 'B'])
        self.assertTrue(torch.allclose(norm, raw.log_softmax(0)))
        self.assertFalse(torch.allclose(raw, norm))


class OOFTests(unittest.TestCase):
    def test_cli_oof_covers_every_question_without_training_on_heldout_ids(self):
        rng = np.random.default_rng(8)
        labels = rng.choice(['A', 'B'], size=80)
        rows = [dict(id=f'q{i}', task='nli', text=f'question-{i}', labels=['A', 'B'], answer='A',
                     sample=sample, prediction=str(labels[i]), completion=COMPLETE.replace('[final] A', '[final] '+str(labels[i])))
                for i in range(80) for sample in range(2)]
        current_fit_ids = set(); fitted_sizes = []; diagnosed = []
        real_fit = diagnose.fit_probes
        def checked_fit(training, vectors, *args, **kwargs):
            nonlocal current_fit_ids
            current_fit_ids = {r['id'] for r in training}
            fitted_sizes.append(len(current_fit_ids))
            return real_fit(training, vectors, *args, **kwargs)
        def fake_hidden(model, tok, text):
            import re
            i = int(re.search(r'question-(\d+)', text).group(1))
            return np.array([[0., 0.], [(-1 if labels[i] == 'A' else 1)*5., i%3]])
        real_diagnose = diagnose.diagnose_row
        def checked_diagnose(row, *args, **kwargs):
            self.assertNotIn(row['id'], current_fit_ids)
            diagnosed.append(row['id'])
            return real_diagnose(row, *args, **kwargs)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); data, out, probe = root/'in', root/'out', root/'probe.pkl'
            write_jsonl(data, rows)
            argv = ['diagnose', '--model', 'tiny', '--rollouts', str(data), '--output', str(out),
                    '--oof-folds', '4', '--fit-probe', str(probe)]
            with patch.object(sys, 'argv', argv), patch.object(diagnose, 'load_model', return_value=(None, TrainingTokenizer([]))), \
                 patch.object(diagnose, 'hidden', side_effect=fake_hidden), patch.object(diagnose, 'diagnose_row', side_effect=checked_diagnose), \
                 patch.object(diagnose, 'fit_probes', side_effect=checked_fit): diagnose.main()
            result = read_jsonl(out)
            self.assertEqual(len(result), len(rows)); self.assertEqual(len(diagnosed), len(rows))
            self.assertEqual(fitted_sizes, [60, 60, 60, 60, 80])
            self.assertTrue(all(r['diagnostic_status'] == 'ok' and 'ECI' not in r and r['bottleneck'] for r in result))
            self.assertEqual({r['oof_fold'] for r in result}, {0, 1, 2, 3})
            for i in range(80):
                self.assertEqual(len({r['oof_fold'] for r in result if r['id'] == f'q{i}'}), 1)
            self.assertTrue(probe.exists())
            import pickle
            with probe.open('rb') as f: self.assertEqual(len(pickle.load(f)['fit_ids']), 80)

    def test_oof_unseen_labels_are_zero_and_recorded(self):
        labels = ['A', 'B'] * 12 + ['C']
        rows = [dict(id=str(i), task='nli', labels=['A', 'B', 'C'], prediction=label, answer=label, completion=COMPLETE)
                for i, label in enumerate(labels)]
        vectors = [{node: np.array([[float(i % 2), i / 100]]) for node in NODES} for i in range(len(rows))]
        result = diagnose.oof_diagnose(rows, vectors, 4)
        rare = result[-1]
        self.assertTrue(rare['probe_unseen_predicted']); self.assertTrue(rare['probe_unseen_gold'])
        self.assertEqual(rare['probe_confidence']['start'], 0.)
        self.assertIn('C', rare['missing_labels'])
        self.assertNotIn('ECI', rare)
        self.assertEqual(len(result), len(rows))

    def test_oof_reports_task_fold_and_class_coverage_errors(self):
        rows = [dict(id=str(i), task='nli', labels=['A', 'B'], prediction='A') for i in range(16)]
        vectors = [{node: np.ones((1, 2)) for node in NODES} for _ in rows]
        with self.assertRaisesRegex(ValueError, 'nli: OOF fold 0:.*at least two observed classes'):
            diagnose.oof_diagnose(rows, vectors, 4)
        with self.assertRaisesRegex(ValueError, 'question groups'):
            diagnose.oof_diagnose(rows[:2], vectors[:2], 4)
        with self.assertRaisesRegex(ValueError, 'at least 2'):
            diagnose.oof_diagnose(rows, vectors, 1)


if __name__ == '__main__': unittest.main()

class BenchmarkConversionTests(unittest.TestCase):
    def test_conversion_and_filtering(self):
        from legal_rl.convert_benchmarks import convert, MULTI
        def row(i, cat, task, answer, text, dataset='test'):
            return dict(sample_id=i, category=cat, task=task, answer=answer,
                        input=text, dataset=dataset, meta={})
        choices = '题目\nA: 一\nB: 二\nC: 三\nD: 四'
        rows = [row('1', 'C', 'choice', 'CA', choices),
                row('2', 'C', 'choice', 'BD', choices),
                row('3', 'G', 'choice', '正确答案:C。', choices),
                row('4', 'B', 'entailment', 'Correct', 'premise'),
                row('5', 'E', 'open', 'answer', 'question'),
                row('6', 'G', 'LEXam 选择4', '2', 'broken\n1. [\n2. \u0027', 'LEXam'),
                row('7', 'A', 'judgment', '{"accusation":["a","b"]}', 'facts', 'CAIL2018'),
                row('8', 'A', 'judgment', '{"accusation":["a"]}', 'facts', 'CAIL2018')]
        kept, dropped = convert(rows)
        self.assertEqual({r['sample_id'] for r in dropped}, {'5', '6', '7'})
        self.assertEqual(kept[0]['answer'], 'AC')
        self.assertEqual(kept[0]['labels'], MULTI)
        self.assertEqual(kept[2]['answer'], 'C')
        self.assertEqual(kept[3]['answer'], 'Yes')
        for r in kept:
            self.assertIn(r['answer'], r['labels'])
            self.assertTrue(all(x['labels'] == r['labels'] for x in kept if x['task'] == r['task']))
        with self.assertRaises(ValueError):
            convert(rows, ['other'])

    def test_prompt_routes(self):
        from legal_rl.common import TASK_SEMANTICS
        tok = TrainingTokenizer([])
        for task, key in [('judgment_charge', 'judgment'), ('rule_yn', 'rule_yn'),
                          ('case_multi_choice', 'case_choice'), ('similar_scm', 'similar_case'),
                          ('legal_interp_rel', 'legal_interp'), ('qa_yn', 'legal_qa'),
                          ('other', 'general')]:
            result = prompt(dict(task=task, labels=['A', 'B'], text='题'), tok)
            self.assertIn(TASK_SEMANTICS[key], result)
            self.assertIn('不得翻译或加标点', result)

    def test_contract_hypotheses_charge_and_minimum(self):
        from legal_rl.convert_benchmarks import convert, CONTRACT_NLI_HYPOTHESES
        def row(i, task, text='clause', meta=None):
            return dict(sample_id=i, category='B', dataset='LegalBench', task='LegalBench/' + task,
                        input=text, answer='Yes', meta=meta or {})
        key = 'contract_nli_no_licensing'
        rows = [row('known', key), row('meta', 'other', meta={'legalbench_task': key}),
                row('existing', 'contract_nli_new', '[Hypothesis]\nExisting hypothesis.'),
                row('unknown', 'contract_nli_new'),
                dict(sample_id='charge', category='A', dataset='CAIL2018', task='x', input='facts',
                     answer='{"accusation":["拐卖[妇女、儿童]"]}', meta={})]
        kept, dropped = convert(rows, charge_labels=['拐卖[妇女、儿童]'])
        self.assertEqual(len(CONTRACT_NLI_HYPOTHESES), 17)
        self.assertIn(CONTRACT_NLI_HYPOTHESES[key], kept[0]['text'])
        self.assertIn('[Hypothesis]', kept[1]['text'])
        self.assertEqual(kept[2]['text'].count('[Hypothesis]'), 1)
        self.assertEqual(dropped[0]['drop_reason'], 'missing_contract_nli_hypothesis')
        self.assertEqual(kept[-1]['answer'], '拐卖妇女、儿童')
        self.assertEqual(kept[-1]['labels'], ['拐卖妇女、儿童'])
        kept, dropped = convert(rows, min_task_samples=2)
        self.assertEqual([r['id'] for r in kept], ['known', 'meta', 'existing'])
        self.assertIn('insufficient_task_samples', [r['drop_reason'] for r in dropped])
        with self.assertRaises(ValueError):
            convert(rows, min_task_samples=-1)

    def test_minimum_task_samples_cli(self):
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'in.jsonl'
            out = Path(tmp) / 'out.jsonl'
            dropped = Path(tmp) / 'drop.jsonl'
            source.write_text(json.dumps(dict(sample_id='x', category='B', dataset='LegalBench',
                                               task='LegalBench/ucc_v_common_law', input='facts',
                                               answer='UCC', meta={})) + '\n')
            command = [sys.executable, '-m', 'legal_rl.convert_benchmarks', str(source),
                       '--output', str(out), '--dropped', str(dropped)]
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual(len(out.read_text().splitlines()), 1)
            subprocess.run(command + ['--min-task-samples', '15'], check=True, capture_output=True)
            self.assertEqual(out.read_text(), '')
            self.assertEqual(json.loads(dropped.read_text())['drop_reason'], 'insufficient_task_samples')
