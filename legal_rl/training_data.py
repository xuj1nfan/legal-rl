"""Load the common training JSONL schema and optional quadrant routing."""
import math

from .common import read_jsonl
from .mechanism import GROUPS
from .splits import validate_disjoint
from .verifiers.legal_verifier import canonical_format


def load_training_rows(path, method, other_splits, quadrants=None, weights=None):
    if set(other_splits) - {'probe', 'dev', 'test'}:
        raise ValueError('other_splits accepts probe, dev and test')
    rows = read_jsonl(path)
    validate_disjoint({'train': rows, **{split: read_jsonl(path) for split, path in other_splits.items()}})
    fields = {'sft': ('response',), 'dpo': ('chosen', 'rejected'), 'grpo': ()}[method]
    identifiers = set()
    supports = {}
    for row in rows:
        sample_id = row.get('sample_id')
        if not isinstance(sample_id, str) or not sample_id or sample_id in identifiers:
            raise ValueError('Training requires a unique, nonempty string sample_id per row')
        identifiers.add(sample_id)
        if row.get('offline_intervention') or 'flipped_completion' in row:
            raise ValueError(f'{sample_id}: use verified training examples in the standard schema')
        for name in ('question_id', 'task_type', 'prompt', *fields):
            if not isinstance(row.get(name), str) or not row[name].strip():
                raise ValueError(f'{sample_id}: {name} must be a nonempty string')
        if row.get('case_id') is not None and (not isinstance(row['case_id'], str) or not row['case_id']):
            raise ValueError(f'{sample_id}: case_id must be a nonempty string')
        for field in fields:
            if not canonical_format(row[field]):
                raise ValueError(f'{sample_id}: {field} must follow the canonical four-slot format')
        if method == 'dpo' and row['chosen'].strip() == row['rejected'].strip():
            raise ValueError(f'{sample_id}: chosen and rejected must differ')
        if method == 'grpo':
            labels = row.get('labels')
            if (not isinstance(labels, list) or len(labels) < 2
                    or any(not isinstance(label, str) or not label or label.strip() != label
                           or '\n' in label or '\r' in label for label in labels)
                    or len(set(labels)) != len(labels) or row.get('answer') not in labels):
                raise ValueError(f'{sample_id}: expected fixed legal labels and a gold answer')
            if row['task_type'] == 'legal_mcqa' and labels != list('ABCD'):
                raise ValueError(f'{sample_id}: legal_mcqa requires ordered labels A through D')
            if supports.setdefault(row['task_type'], labels) != labels:
                raise ValueError(f'{sample_id}: legal label support differs within task')
        if row.get('initial_eci') not in (None, 0, 1):
            raise ValueError(f'{sample_id}: initial_eci must be binary or null')
        auc = row.get('initial_ccr_auc')
        if auc is not None and (not isinstance(auc, (int, float)) or not math.isfinite(auc) or auc < 0):
            raise ValueError(f'{sample_id}: initial_ccr_auc must be nonnegative and finite')
        if row.get('initial_quadrant') not in (*GROUPS, None):
            raise ValueError(f'{sample_id}: unknown initial_quadrant')
    if quadrants is not None:
        if not set(quadrants).issubset(GROUPS):
            raise ValueError('Unknown training quadrant')
        rows = [row for row in rows if row.get('initial_quadrant') in quadrants]
    sampling_weights = None
    if weights is not None:
        if set(weights) - set(GROUPS) or any(not math.isfinite(w) or w < 0 for w in weights.values()):
            raise ValueError('Quadrant weights must be finite, nonnegative and use supported names')
        sampling_weights = [weights.get(row.get('initial_quadrant'), 0) for row in rows]
        if not any(sampling_weights):
            raise ValueError('Quadrant weights exclude every training sample')
        positive = [(row, weight) for row, weight in zip(rows, sampling_weights) if weight]
        rows, sampling_weights = map(list, zip(*positive))
    if not rows:
        raise ValueError('Training set is empty after filtering')
    return rows, sampling_weights
