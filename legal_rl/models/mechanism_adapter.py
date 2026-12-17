"""Shared scoring over fixed verbalizer token sequences and architecture-specific CCR."""
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
import inspect
import warnings

import torch

from ..common import final_parts, generate, parse, prompt, structured_slots, target_logprobs
from ..process_metrics import ANCHOR, early_metrics, integrate, log_distribution, positions_for, reasoning_offsets


@dataclass
class Candidates:
    labels: list[str]
    verbalizers: list[str]
    token_ids: list[list[int]]
    terminated_with_eos: bool

    @property
    def lengths(self):
        return [len(ids) for ids in self.token_ids]


class MechanismAdapter(ABC):
    default_protocol: str

    def __init__(self, model, tokenizer):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.anchor_ids = tokenizer.encode(ANCHOR, add_special_tokens=False)
        if not self.anchor_ids:
            raise ValueError('The fixed CCR scoring anchor must have at least one token')
        base = model.get_base_model() if hasattr(model, 'peft_config') else model
        self.supports_logits_to_keep = 'logits_to_keep' in inspect.signature(base.forward).parameters
        self.candidate_cache = {}

    def encode_candidates(self, candidates: list[str]) -> Candidates:
        if (len(candidates) < 2 or any(not isinstance(x, str) or not x or x.strip() != x
                                       or any(c in x for c in '\r\n') for x in candidates)
                or len(set(candidates)) != len(candidates)):
            raise ValueError('Expected at least two distinct, nonempty single-line labels')
        key = tuple(candidates)
        if key in self.candidate_cache:
            return self.candidate_cache[key]
        verbalizers = [' ' + label for label in candidates]
        ids = [self.tokenizer.encode(text, add_special_tokens=False) for text in verbalizers]
        if not all(ids) or len(set(map(tuple, ids))) != len(ids):
            raise ValueError('Candidate verbalizers must have distinct nonempty token encodings')
        eos = self.tokenizer.eos_token_id
        overlap = any(len(a) < len(b) and a == b[:len(a)] for a in ids for b in ids)
        if overlap:
            if eos is None or any(eos in sequence for sequence in ids):
                raise ValueError('Overlapping candidate encodings require a distinct EOS terminator')
            ids = [sequence + [eos] for sequence in ids]
        encoded = Candidates(list(candidates), verbalizers, ids, overlap)
        if len(set(encoded.lengths)) > 1:
            warnings.warn('Candidate token lengths differ. Run the length-normalized sensitivity analysis.',
                          stacklevel=2)
        self.candidate_cache[key] = encoded
        return encoded

    def score_candidates(self, input_ids, attention_mask, candidate_token_ids, tau=1.5, length_norm=False):
        """Score one context. Standard 1D or batch-of-one 2D padding masks are accepted."""
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.as_tensor(input_ids)
        if input_ids.ndim == 2 and input_ids.shape[0] == 1:
            input_ids = input_ids[0]
        if input_ids.ndim != 1:
            raise ValueError('Expected one context')
        if attention_mask is not None:
            mask = torch.as_tensor(attention_mask, device=input_ids.device)
            if tuple(mask.shape) not in (tuple(input_ids.shape), (1, input_ids.numel())):
                raise ValueError('Padding mask must align with the context')
            if not ((mask == 0) | (mask == 1)).all():
                raise ValueError('Expected a binary padding mask')
            mask = mask.reshape(-1).bool()
            positions = mask.nonzero().flatten()
            if positions.numel() and int(positions[-1] - positions[0] + 1) != positions.numel():
                raise ValueError('Context padding must be outside the valid tokens')
            input_ids = input_ids[mask]
        sequences = (candidate_token_ids.token_ids if isinstance(candidate_token_ids, Candidates)
                     else candidate_token_ids)
        scores = self._candidate_scores(input_ids.tolist(), sequences, length_norm=length_norm)
        return log_distribution(scores, tau).exp()

    @abstractmethod
    def blocked_inputs(self, ids, prompt_end, reasoning_end, protocol):
        """Return input IDs and kwargs for the intervention on one tensor batch."""

    @abstractmethod
    def pathway_metadata(self, protocol):
        """Validate the protocol and describe the graph paths covered."""

    @torch.inference_mode()
    def answer_logits(self, ids, count, *, block=None):
        """Logits for the anchor's last token and every teacher-forced candidate query."""
        kwargs = {}
        if block is not None:
            ids, kwargs = self.blocked_inputs(ids, *block)
        if self.supports_logits_to_keep:
            kwargs['logits_to_keep'] = count
        return self.model(input_ids=ids, use_cache=False, **kwargs).logits[:, -count:].float()

    def _candidate_scores(self, prefix, sequences, length_norm=False, block=None):
        if not prefix or len(sequences) < 2 or any(not len(ids) for ids in sequences):
            raise ValueError('Scoring requires a nonempty prefix and two or more nonempty candidates')
        by_length = defaultdict(list)
        for index, tokens in enumerate(sequences):
            by_length[len(tokens)].append(index)
        scores = torch.empty(len(sequences), dtype=torch.float64)
        for length, indices in by_length.items():
            input_len = len(prefix) + length - 1
            batch_size = min(8, max(1, (8 * 2048**2) // input_len**2))
            for start in range(0, len(indices), batch_size):
                batch = indices[start:start + batch_size]
                targets = torch.tensor([sequences[i] for i in batch], device=self.model.device)
                contexts = targets.new_tensor(prefix).expand(len(batch), -1)
                if length == 1:
                    logits = self.answer_logits(contexts[:1], 1, block=block).expand(len(batch), -1, -1)
                else:
                    logits = self.answer_logits(torch.cat((contexts, targets[:, :-1]), dim=1), length, block=block)
                values = target_logprobs(logits, targets).double().sum(-1)
                scores[batch] = (values / length if length_norm else values).cpu()
        return scores

    def trajectory(self, prompt_ids, generated_ids, completion, labels, *, allow_empty_conclusion=False):
        slots, prediction = parse(completion, labels)
        try:
            before, _, _ = final_parts(completion, allow_empty=allow_empty_conclusion)
        except ValueError:
            before = None
        try:
            structured_slots(completion)
            valid = True
        except ValueError:
            valid = False
        length, offsets, crossing, spans = (0, {}, [], {}) if before is None else reasoning_offsets(
            self.tokenizer, generated_ids, completion, before)
        return dict(prompt_ids=prompt_ids, generated_ids=generated_ids, completion=completion,
                    prediction=prediction, slots=slots, structure_valid=valid,
                    trajectory_len=length, slot_offsets=offsets, slot_count=len(offsets),
                    crossing_boundaries=crossing, slot_token_boundaries=spans)

    def generate_structured_cot(self, prompt, max_new_tokens, *, candidates, temperature=0,
                                allow_empty_conclusion=False):
        completions, prompt_ids, generated = generate(
            self.model, self.tokenizer, prompt, 1, max_new_tokens, temperature, return_tokens=True)
        return self.trajectory(prompt_ids, generated[0], completions[0], candidates,
                               allow_empty_conclusion=allow_empty_conclusion)

    def start_scores(self, sample):
        labels = sample['labels']
        ids = sample.get('prompt_ids')
        if ids is None:
            ids = self.tokenizer.encode(prompt(sample, self.tokenizer), add_special_tokens=False)
        if sample.get('eci_start') == 'anchored':
            ids = ids + self.anchor_ids
        return self._candidate_scores(ids, self.encode_candidates(labels).token_ids,
                                      length_norm=sample.get('length_norm', False))

    def compute_eci(self, sample, *, start_scores=None):
        labels = sample['labels']
        prediction = sample.get('prediction')
        if prediction not in labels and sample.get('eci_start') != 'anchored':
            raise ValueError('illegal_final_label')
        scores = self.start_scores(sample) if start_scores is None else start_scores
        index = labels.index(prediction) if prediction in labels else None
        return {'labels': labels, **early_metrics(scores, index, sample.get('tau', 1.5))}

    def compute_ccr_curve(self, sample, trajectory, measure_points, protocol="masked", tau=1.5,
                          *, anchored_start_scores=None):
        metadata = self.pathway_metadata(protocol)
        labels = sample['labels']
        sequences = self.encode_candidates(labels).token_ids
        prompt_ids = trajectory['prompt_ids']
        generated = trajectory['generated_ids']
        length = trajectory['trajectory_len']
        if length < 1 or length > len(generated):
            raise ValueError('no_complete_reasoning_token')
        points = positions_for(length, trajectory['slot_offsets'], measure_points)
        length_norm = sample.get('length_norm', False)
        curve = []
        for t in points:
            context = prompt_ids + generated[:t] + self.anchor_ids
            scores = (anchored_start_scores if t == 0 and anchored_start_scores is not None
                      else self._candidate_scores(context, sequences, length_norm))
            log_p = log_distribution(scores, tau)
            log_q = (log_distribution(self._candidate_scores(context, sequences, length_norm,
                                                              (len(prompt_ids), len(prompt_ids) + t, protocol)), tau)
                     if t else log_p)
            curve.append(dict(t=t, p_full=log_p.exp().tolist(), p_blocked=log_q.exp().tolist(),
                              d=max(0.0, float((log_p.exp() * (log_p - log_q)).sum()))))
        auc = integrate(curve)
        return dict(labels=labels, curve=curve, ccr_auc=auc, ccr_mean=auc / length, trajectory_len=length,
                    slot_count=trajectory['slot_count'], **metadata)
