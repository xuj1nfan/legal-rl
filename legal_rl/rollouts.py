"""Generate legal trajectories and optionally measure ECI and CCR."""
import argparse
import math
from pathlib import Path

from tqdm import tqdm

from .common import (final_parts, generate, label_logprobs, load_model, parse, prompt, read_jsonl,
                     saved_jsonl_prefix, seed_all, final_prefix, write_jsonl)
from .diagnose import ccr_endpoint_legacy
from .models.architectures import GEMMA4_TYPES, adapter_for
from .models.config import checkpoint_source, read_config
from .process_metrics import ANCHOR, CCR_TEMPERATURE, PROTOCOL, integrate, sampled_positions, timed
from .verifiers.legal_verifier import canonical_format


def mechanism_row(adapter, item, trajectory, settings):
    prediction = trajectory['prediction']
    anchored = settings.get('eci_start') == 'anchored'
    encoded = adapter.encode_candidates(item['labels'])
    result = dict(eci_status='illegal_final_label', ccr_status='illegal_final_label',
                  candidate_verbalizers=encoded.verbalizers, candidate_token_ids=encoded.token_ids,
                  candidate_token_lengths=encoded.lengths, candidate_terminates_with_eos=encoded.terminated_with_eos,
                  scoring_anchor=ANCHOR, scoring_anchor_ids=adapter.anchor_ids,
                  prompt_token_count=len(trajectory['prompt_ids']),
                  generated_token_ids=trajectory['generated_ids'],
                  slot_offsets=trajectory['slot_offsets'], slot_count=trajectory['slot_count'],
                  slot_token_boundaries=trajectory['slot_token_boundaries'],
                  crossing_boundaries=trajectory['crossing_boundaries'],
                  structure_valid=trajectory['structure_valid'], trajectory_len=trajectory['trajectory_len'],
                  reasoning_tokens=trajectory['trajectory_len'])
    sample = {**item, **trajectory, 'length_norm': settings['length_norm'], 'tau': settings['CCR_temperature']}
    if prediction is None and not anchored:
        return result
    start_scores = None
    if anchored:
        sample['eci_start'] = 'anchored'
        start_scores, result['eci_cost'] = timed(adapter.model, lambda: adapter.start_scores(sample))
        eci = adapter.compute_eci(sample, start_scores=start_scores)
        try:
            _, _, final_line = final_parts(trajectory['completion'], allow_empty=True)
            parse_status = ('legal_label' if prediction is not None else
                            'illegal_conclusion_line' if final_line else 'empty_conclusion')
        except ValueError:
            parse_status = 'missing_final_marker'
        start = item['labels'][int(start_scores.argmax())]
        result.update(gold=item['answer'], strict_prediction=prediction, parse_status=parse_status,
                      label_legal=prediction is not None,
                      format_valid=prediction is not None and canonical_format(trajectory['completion']),
                      start_prediction=start, start_correct=start == item['answer'],
                      end_prediction=None, end_correct=None, end_tied=None, p_end=None,
                      ccr_auc=None, ccr_mean=None, CCR_AUC=None, CCR_mean=None,
                      CCR_curve=[], curve=[], measurement_points=0, sampled_token_positions=[],
                      delta_gold_mean=None, delta_gold_end=None,
                      ccr_status='missing_final_marker' if parse_status == 'missing_final_marker'
                      else 'no_complete_reasoning_token')
    else:
        eci, result['eci_cost'] = timed(adapter.model, lambda: adapter.compute_eci(sample))
    result.update(eci, eci_status='ok' if prediction is not None else 'illegal_final_label',
                  ECI=eci['eci'], EarlyRank=eci['early_rank'],
                  P0_final=eci['p0_y_hat'], P0_scores=eci['p0_scores'], P0=eci['p0'],
                  Top1Margin=eci['margin_0'], top1_tied=eci['is_tie'],
                  final_tied_first=None if prediction is None else bool(eci['eci'] and eci['is_tie']))
    if not trajectory['trajectory_len']:
        if anchored:
            if result['parse_status'] != 'missing_final_marker':
                result.update(p_end=eci['p0'], end_prediction=result['start_prediction'],
                              end_correct=result['start_correct'], end_tied=eci['is_tie'])
            return result
        return {**result, 'ccr_status': 'no_complete_reasoning_token'}
    if settings['measure_points'] == 'slots' and not trajectory['slot_offsets']:
        return {**result, 'ccr_status': 'missing_slot_boundaries'}
    protocol = settings['ccr_protocol'].removeprefix('CCR-')
    ccr, result['ccr_cost'] = timed(adapter.model, lambda: adapter.compute_ccr_curve(
        sample, trajectory, settings['measure_points'], protocol, settings['CCR_temperature'],
        anchored_start_scores=start_scores))
    if anchored:
        curve = ccr['curve']
        endpoint = curve[-1]['p_full']
        end = item['labels'][endpoint.index(max(endpoint))]
        gold = item['labels'].index(item['answer'])
        for node in curve:
            full, blocked = node['p_full'][gold], node['p_blocked'][gold]
            node['delta_gold'] = math.log(max(full, 1e-12)) - math.log(max(blocked, 1e-12))
        length = ccr['trajectory_len']
        result.update(p_end=endpoint, end_prediction=end, end_correct=end == item['answer'],
                      end_tied=endpoint.count(max(endpoint)) > 1,
                      sampled_token_positions=sampled_positions(length, settings['measure_points']),
                      delta_gold_mean=integrate(curve, 'delta_gold') / length,
                      delta_gold_end=curve[-1]['delta_gold'],
                      gold_full_clipped=sum(n['p_full'][gold] < 1e-12 for n in curve),
                      gold_blocked_clipped=sum(n['p_blocked'][gold] < 1e-12 for n in curve))
    return {**result, **ccr, 'ccr_status': 'ok', 'CCR_AUC': ccr['ccr_auc'], 'CCR_mean': ccr['ccr_mean'],
            'CCR_curve': ccr['curve'], 'measurement_points': len(ccr['curve'])}


def rollout_rows(items, model, tok, args, adapter, metadata):
    for item in tqdm(items):
        prefix = prompt(item, tok)
        measurement = {}
        if adapter:
            trajectory = adapter.generate_structured_cot(
                prefix, args.max_new_tokens, candidates=item['labels'], temperature=args.temperature,
                allow_empty_conclusion=metadata.get('eci_start') == 'anchored')
            completions = [trajectory['completion']]
            measurement = mechanism_row(adapter, item, trajectory, metadata)
        else:
            completions = generate(model, tok, prefix, args.samples, args.max_new_tokens, args.temperature)
        for i, completion in enumerate(completions):
            slots, answer = parse(completion, item['labels'])
            scores = {}
            if args.score_labels and answer is not None:
                gold = item['labels'].index(item['answer'])
                scores['gold_nll'] = -float(label_logprobs(
                    model, tok, final_prefix(prefix, completion), item['labels'], normalize=False)[gold])
            if args.ccr_endpoint_legacy:
                scores['ccr_endpoint_legacy'] = None
                if answer is not None:
                    try:
                        scores['ccr_endpoint_legacy'] = ccr_endpoint_legacy(model, tok, prefix, completion)
                    except ValueError:
                        pass
            yield {**item, **measurement, **metadata, **scores, 'sample': i, 'completion': completion,
                   'slots': slots, 'prediction': answer, 'correct': answer == item['answer']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model'); p.add_argument('--adapter')
    p.add_argument('--model-config'); p.add_argument('--checkpoint')
    p.add_argument('--data', required=True); p.add_argument('--output', required=True)
    p.add_argument('--samples', type=int, default=1); p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--max-new-tokens', type=int, default=256); p.add_argument('--seed', type=int, default=42)
    p.add_argument('--score-labels', action='store_true')
    p.add_argument('--mechanism', action='store_true')
    p.add_argument('--ccr-endpoint-legacy', action='store_true')
    p.add_argument('--protocol', choices=('masked', 'replay'))
    p.add_argument('--tau', type=float, default=1.5)
    p.add_argument('--eci-start', choices=('legacy', 'anchored'), default='legacy')
    p.add_argument('--length-norm', action='store_true')
    p.add_argument('--measure-points', default='11', help='slots or a count between 10 and 20')
    p.add_argument('--limit', type=int, help='Evaluate only the first N input rows')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    if a.mechanism and a.samples != 1:
        p.error('--mechanism requires exactly one rollout per question')
    if a.resume and (not a.mechanism or a.temperature != 0):
        p.error('--resume requires --mechanism --temperature 0')
    if (min(a.samples, a.max_new_tokens) < 1 or not math.isfinite(a.tau) or a.tau <= 0
            or not math.isfinite(a.temperature) or a.temperature < 0):
        p.error('Invalid generation count or temperature')
    points = a.measure_points
    if points != 'slots':
        if not points.isdecimal() or not 10 <= int(points) <= 20:
            p.error('--measure-points must be slots or a number from 10 to 20')
        points = int(points)
    if a.eci_start == 'anchored' and (not a.mechanism or a.tau != CCR_TEMPERATURE
                                      or a.length_norm or points != 11):
        p.error('Anchored ECI requires --mechanism --tau 1.5 --measure-points 11 and summed scores')

    config = read_config(a.model_config) if a.model_config else {}
    base_path, adapter_path, base_id, checkpoint, checkpoint_kind = checkpoint_source(
        a.checkpoint, a.model or (config.get('model') if not a.checkpoint else None), a.adapter)
    if base_path is None:
        p.error('Specify --model, --model-config or --checkpoint')
    if a.limit is not None and a.limit < 1:
        p.error('--limit must be positive')
    items = read_jsonl(a.data)[:a.limit]
    if not items:
        p.error('Evaluation data is empty')
    supports = {}
    for item in items:
        item.setdefault('id', item.get('question_id', item.get('sample_id')))
        item.setdefault('task', item.get('task_type'))
        if a.eci_start == 'anchored':
            item.setdefault('question_id', item['id'])
        if not item['id'] or not item['task'] or item['answer'] not in item['labels']:
            p.error('Each evaluation row requires an ID, task and legal gold answer')
        if a.mechanism and (supports.setdefault(item['task'], item['labels']) != item['labels']
                            or item['task'] in ('case_single_choice', 'legal_mcqa') and item['labels'] != list('ABCD')):
            p.error(f"{item['id']}: expected fixed, ordered legal labels for this task")
    if a.mechanism and len({r['id'] for r in items}) != len(items):
        p.error('Mechanism evaluation requires unique question rows')

    seed_all(a.seed)
    model, tok = load_model(base_path, adapter_path, device=a.device)
    architecture = config.get('architecture')
    allowed_types = {'llama': {'llama'}, 'qwen35': {'qwen3_5', 'qwen3_5_text'}, 'gemma4': GEMMA4_TYPES}
    if architecture and model.config.model_type not in allowed_types.get(architecture, set()):
        p.error(f'Configuration architecture {architecture} differs from loaded model type')
    adapter = adapter_for(model, tok) if a.mechanism else None
    metadata = dict(model=base_id, checkpoint_adapter=adapter_path, rollout_temperature=a.temperature,
                    rollout_max_new_tokens=a.max_new_tokens, rollout_seed=a.seed,
                    prediction_source='first_rollout_final', checkpoint=checkpoint, checkpoint_kind=checkpoint_kind)
    if adapter:
        protocol = a.protocol or config.get('protocol') or adapter.default_protocol
        metadata.update(adapter.pathway_metadata(protocol), candidate_protocol=PROTOCOL,
                        CCR_temperature=a.tau, length_norm=a.length_norm, measure_points=points,
                        record_endpoint_legacy=a.ccr_endpoint_legacy)
        if a.eci_start == 'anchored':
            metadata.update(eci_start='anchored', model_type=model.config.model_type,
                            architecture=type(adapter).__name__)
        if a.ccr_endpoint_legacy and model.config.model_type not in ('llama', 'qwen3'):
            p.error('The historical endpoint contrast requires eager full attention')
        output = Path(a.output)
        if a.resume:
            fields = ('id', 'task', 'text', 'labels', 'answer')
            if a.eci_start == 'anchored':
                fields += ('question_id', 'case_id')
            saved = saved_jsonl_prefix(output, items, fields, {**metadata, 'eci_start': metadata.get('eci_start')})
            if any(('gold_nll' in row) != (a.score_labels and row['prediction'] is not None) for row in saved):
                p.error('Saved rows use a different --score-labels setting')
            items = items[len(saved):]
            if not items and output.is_file():
                return
        elif output.exists():
            p.error('Mechanism output already exists. Use a fresh output path or --resume.')
        print(f"{metadata['ccr_protocol']} | {metadata['intervention']} | output {a.output}", flush=True)
    elif a.ccr_endpoint_legacy:
        p.error('--ccr-endpoint-legacy requires --mechanism')
    write_jsonl(a.output, rollout_rows(items, model, tok, a, adapter, metadata),
                append=a.resume, line_buffered=a.mechanism)


if __name__ == '__main__':
    main()
