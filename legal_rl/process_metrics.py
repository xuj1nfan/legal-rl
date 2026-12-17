"""Model-independent ECI, trajectory boundary and CCR integration utilities."""
import math
from time import perf_counter

import torch

from .common import structured_slots
from .structure import ALIASES, ANY_SLOT, MARKERS

PROTOCOL = 'fixed-verbalizer-v2'
ANCHOR = f'[{MARKERS["final"]}]'
CCR_TEMPERATURE = 1.5


def log_distribution(scores, tau):
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError('tau must be positive and finite')
    if not torch.isfinite(scores).all():
        raise ValueError('Candidate log scores must be finite')
    return (scores.double() / tau).log_softmax(0)


def early_metrics(scores, final_index, tau=CCR_TEMPERATURE):
    probabilities = log_distribution(scores, tau).exp()
    maximum = scores.max()
    top = probabilities.topk(2).values
    final = scores[final_index] if final_index is not None else None
    return dict(eci=int(final == maximum) if final is not None else None,
                early_rank=1 + int((scores > final).sum()) if final is not None else None,
                p0_y_hat=float(probabilities[final_index]) if final is not None else None,
                margin_0=float(top[0] - top[1]),
                is_tie=bool((scores == maximum).sum() > 1),
                p0=probabilities.tolist(), p0_scores=scores.tolist())


def reasoning_offsets(tok, generated, completion, before):
    """Find literal sampled token boundaries without re-encoding generated text."""
    try:
        ends = structured_slots(completion)
        starts = {ALIASES[marker.group(1).lower()]: marker.start()
                  for marker in ANY_SLOT.finditer(completion)}
    except ValueError:
        ends, starts = {}, {}
    ends['reasoning'] = len(before)
    if 'final' in starts:
        marker = ANY_SLOT.match(completion, starts['final'])
        tail = completion[marker.end():]
        answer = tail.lstrip().splitlines()[0].rstrip()
        ends['final'] = marker.end() + len(tail) - len(tail.lstrip()) + len(answer)
    boundaries = {**ends, **{f'{key}_start': char for key, char in starts.items()}}

    # A partial UTF-8 byte sequence can decode to a replacement character.
    decoded_ends = []
    for i in range(len(generated) + 1):
        prefix = tok.decode(generated[:i], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if completion.startswith(prefix):
            decoded_ends.append((i, len(prefix)))
    offsets, crossing = {}, []
    for name, char in boundaries.items():
        offset, reached = next((i, end) for i, end in reversed(decoded_ends) if end <= char)
        offsets[name] = offset
        if reached != char:
            crossing.append(name)
    length = offsets['reasoning']
    spans = {name: {'start': offsets[f'{name}_start'], 'end': offsets[name]} for name in starts}
    slot_ends = {name: offsets[name] for name in starts if name != 'final' and offsets[name] > 0}
    return length, slot_ends, crossing, spans


def sampled_positions(length, count):
    if not 10 <= count <= 20:
        raise ValueError('Choose 10–20 equally spaced measurement points')
    return [round(i * length / (count - 1)) for i in range(count)]


def positions_for(length, slots, measure_points):
    if measure_points == 'slots':
        if not slots:
            raise ValueError('Slot measurement requires a complete structured trajectory')
        points = slots.values()
    elif isinstance(measure_points, int):
        points = sampled_positions(length, measure_points)
    else:
        points = tuple(measure_points)
        if any(type(t) is not int or not 0 <= t <= length for t in points):
            raise ValueError('Measurement offsets must be integer Token positions between 0 and L')
    return sorted({0, length, *points})


def integrate(curve, field='d'):
    return sum((b['t'] - a['t']) * (a[field] + b[field]) / 2 for a, b in zip(curve, curve[1:]))


def timed(model, operation):
    cuda = model.device.type == 'cuda'
    if cuda:
        torch.cuda.synchronize(model.device)
        torch.cuda.reset_peak_memory_stats(model.device)
    start = perf_counter()
    result = operation()
    if cuda:
        torch.cuda.synchronize(model.device)
    return result, {'seconds': perf_counter() - start,
                    'peak_cuda_bytes': torch.cuda.max_memory_allocated(model.device) if cuda else None}
