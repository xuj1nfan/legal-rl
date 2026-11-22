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
from legal_rl.diagnose import node_prefixes, ccr, reasoning_mask, fit_probes, diagnose_row, NODES
from legal_rl.prepare import prepare_rows
from legal_rl.analyze import aggregate_flips, correlations
from legal_rl.common import seed_all
from legal_rl import train, diagnose
from tokenizers import Tokenizer as FastTokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast
from legal_rl.train import sampled_tokens, token_logprob
from legal_rl.common import parse, flip_prefix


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
        value = ccr(model, CharTokenizer(), 'input', '[facts] yes: x\n[final] A')
        self.assertTrue(np.isfinite(value)); self.assertGreaterEqual(value, 0)
        mask = reasoning_mask(10, 3, 7, torch.float32, 'cpu')[0, 0]
        self.assertTrue((mask[7:, 3:7] < -1e20).all())
        self.assertTrue((mask[7:, :3] == 0).all())
        self.assertEqual(mask[8, 9], torch.finfo(torch.float32).min)

    def test_probes_are_per_node_and_selected_layer(self):
        rows, vectors = [], []
        for i in range(80):
            label = 'A' if i%2 == 0 else 'B'
            rows.append(dict(id=str(i), task='nli', labels=['A', 'B'], prediction=label, answer='A'))
            vectors.append({node: np.array([[0., 0.], [(-1 if label == 'A' else 1)*5., i%3]]) for node in NODES})
        bundle = fit_probes(rows, vectors)
        task = bundle['tasks']['nli']
        self.assertEqual(task['layer'], 1)
        self.assertEqual(len({id(p) for p in task['probes'].values()}), len(NODES))
        diagnosed = diagnose_row(rows[1], vectors[1], task, .1)
        self.assertIn('gold_confidence', diagnosed)
        self.assertLess(diagnosed['gold_confidence']['start'], diagnosed['probe_confidence']['start'])
        self.assertTrue(0 <= diagnosed['ECI'] <= 1)

    def test_prepare_wrong_seed_and_aggregate_denominator(self):
        seed = dict(id='x', task='nli', ECI=.2, CCR=.1, correct=False, diagnostic_status='ok',
                    completion='[facts] yes: x\n[rule] no: y\n[exception] yes: z\n[final] B', bottleneck='rule')
        prepared = prepare_rows([seed])[0]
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
                    '--group-size', '2', '--steps', '5', '--token-budget', '4', '--update-budget', '2']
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
            with probe.open('wb') as f: pickle.dump(dict(version=2, fit_ids=['x']), f)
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
            source.write_text(json.dumps({'id': 'a', 'ECI': .2, 'CCR': .1, 'U': .5, 'Q': None})+'\n')
            subprocess.run([sys.executable, '-m', 'legal_rl.analyze', 'select', '--data', str(source), '--output', str(output), '--count', '1'], check=True)
            self.assertEqual(json.loads(output.read_text())['id'], 'a')

if __name__ == '__main__': unittest.main()
