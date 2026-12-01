"""Shared on-policy token sampling and teacher-forced likelihoods."""
import copy
import inspect

import torch
import torch.nn.functional as F


def token_logprob(model, prefix_ids, suffix_ids, temperature):
    ids = torch.cat((prefix_ids, suffix_ids.unsqueeze(0)), dim=1)
    logits = model(ids).logits[0, prefix_ids.shape[1]-1:-1].float() / temperature
    return F.log_softmax(logits, -1).gather(1, suffix_ids[:, None]).squeeze(1)


def sampled_tokens(model, tok, prefix, n, max_new_tokens, temperature):
    inputs = tok(prefix, return_tensors="pt", add_special_tokens=False).to(model.device)
    config = copy.deepcopy(model.generation_config)
    config.do_sample = True
    config.temperature = temperature
    config.top_k = 0
    config.top_p = 1.0
    config.num_return_sequences = n
    config.max_new_tokens = max_new_tokens
    config.pad_token_id = tok.pad_token_id
    # Reset every standard sampling/logit processor that would alter policy logits.
    for name, value in {'min_p': None, 'typical_p': 1.0, 'epsilon_cutoff': 0.0,
                        'eta_cutoff': 0.0, 'repetition_penalty': 1.0,
                        'encoder_repetition_penalty': 1.0, 'no_repeat_ngram_size': 0,
                        'bad_words_ids': None, 'suppress_tokens': None,
                        'begin_suppress_tokens': None, 'forced_bos_token_id': None,
                        'forced_eos_token_id': None, 'min_length': 0, 'min_new_tokens': None,
                        'sequence_bias': None, 'renormalize_logits': False,
                        'penalty_alpha': None, 'num_beams': 1,
                        'num_beam_groups': 1, 'diversity_penalty': 0.0,
                        'guidance_scale': None, 'watermarking_config': None,
                        'token_healing': False}.items():
        if hasattr(config, name): setattr(config, name, value)
    with torch.no_grad():
        base_model = model.get_base_model() if hasattr(model, 'get_base_model') else model
        options = {'use_model_defaults': False} if 'use_model_defaults' in inspect.signature(base_model.generate).parameters else {}
        outputs = model.generate(**inputs, generation_config=config, **options)
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    samples = []
    for output in outputs:
        suffix = output[inputs.input_ids.shape[1]:]
        for i, token in enumerate(suffix.tolist()):
            if token in eos:
                suffix = suffix[:i+1]
                break
        samples.append(suffix)
    return inputs.input_ids, samples
