"""Read model configuration and resolve evaluation checkpoint manifests."""
import json
from pathlib import Path

import yaml


def read_config(path):
    with open(path, encoding='utf-8') as handle:
        values = yaml.safe_load(handle)
    if not isinstance(values, dict):
        raise ValueError(f'{path}: expected a configuration mapping')
    return values


def checkpoint_source(path, model, adapter):
    if path is None:
        return model, adapter, model, adapter or model, 'lora' if adapter else 'external'
    if adapter:
        raise ValueError('--checkpoint already determines the adapter')
    root = Path(path).resolve()
    manifest = json.loads((root / 'checkpoint.json').read_text(encoding='utf-8'))
    base = manifest['base_model']
    if model is not None and model != base and str(Path(model).resolve()) != base:
        raise ValueError('Model does not match the checkpoint base')
    kind = manifest['kind']
    if kind == 'base':
        return base, None, base, str(root), kind
    if kind == 'lora':
        return base, str(root), base, str(root), kind
    if kind == 'full':
        return str(root), None, base, str(root), kind
    raise ValueError(f'Unexpected checkpoint kind {kind}')
