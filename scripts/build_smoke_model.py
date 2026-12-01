"""Create a local tiny Gemma 4 with a learnable synthetic legal-response distribution."""
import argparse
from pathlib import Path
import re

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig, PreTrainedTokenizerFast

from legal_rl.common import read_jsonl, render_prompt, seed_all
from legal_rl.post_train import batch_for, token_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    files = Path(__file__).resolve().parents[1] / 'data' / 'mock'
    sft = read_jsonl(files / 'sft.jsonl')
    training = [*sft, *read_jsonl(files / 'grpo.jsonl')]
    prompts = [row['prompt'] for row in training]
    phrases = [*prompts, *(row['response'] for row in sft)]
    phrases.extend(row['rejected'] for row in read_jsonl(files / 'dpo.jsonl'))
    # All toy sample markers share the unknown token. They are bookkeeping
    # fields in the synthetic problem text and do not govern the answer.
    words = {word for word in ' '.join(phrases).split() if not re.fullmatch(r'train-\d+', word)}
    words = sorted(words | {'A', 'B', 'C', 'D', '甲类罪', '乙类罪'})
    vocabulary = {token: i for i, token in enumerate(['<pad>', '<unk>', '<eos>', *words])}
    backend = Tokenizer(WordLevel(vocabulary, unk_token='<unk>'))
    backend.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='<unk>', pad_token='<pad>', eos_token='<eos>')

    seed_all(12)
    text_config = Gemma4TextConfig(
        vocab_size=len(vocabulary), bos_token_id=None, eos_token_id=2, pad_token_id=0,
        hidden_size=48, intermediate_size=80, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, num_global_key_value_heads=2, head_dim=12, global_head_dim=12,
        max_position_embeddings=512, sliding_window=32, num_kv_shared_layers=2,
        layer_types=['sliding_attention', 'full_attention'] * 2,
        hidden_size_per_layer_input=4, vocab_size_per_layer_input=len(vocabulary))
    model = Gemma4ForConditionalGeneration(Gemma4Config(
        text_config=text_config, eos_token_id=2, pad_token_id=0, attn_implementation='eager'))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.009)
    batches = []
    expected = {row['task_type']: row['response'] for row in sft[:2]}
    for row in training:
        prefix = tok.encode(render_prompt(row['prompt'], tok), add_special_tokens=False)
        chosen = tok.encode(expected[row['task_type']], add_special_tokens=False) + [tok.eos_token_id]
        alternative = list(chosen)
        alternative[-2] = vocabulary['B' if row['task_type'] == 'legal_mcqa' else '乙类罪']
        batches.append(batch_for(prefix, [chosen, alternative], tok.pad_token_id, 'cpu'))

    # Fit template tokens and leave variation at the answer position so online
    # GRPO sees both positive and negative rewards in the same group.
    for step in range(384):
        optimizer.zero_grad()
        scores = token_scores(model, batches[step % len(batches)], True).sum(dim=1)
        loss = -(0.75 * scores[0] + 0.25 * scores[1]) / batches[0][2].shape[1]
        loss.backward()
        optimizer.step()
    model.save_pretrained(args.output)
    tok.save_pretrained(args.output)


if __name__ == '__main__':
    main()
