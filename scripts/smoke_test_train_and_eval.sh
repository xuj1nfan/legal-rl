#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

device="${SMOKE_DEVICE:-cpu}"
case "$device" in
  cpu)
    export CUDA_VISIBLE_DEVICES=""
    eval_device=cpu
    mixed_precision=no
    ;;
  cuda)
    eval_device=cuda:0
    mixed_precision=bf16
    ;;
  *)
    echo 'SMOKE_DEVICE must be cpu or cuda' >&2
    exit 2
    ;;
esac
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
python_bin="${PYTHON_BIN:-python3}"
out="${1:-$(mktemp -d "$PWD/runs/post-training-smoke.XXXXXX" 2>/dev/null || mktemp -d)}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
if [[ -n "$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Smoke output directory must be empty: $out" >&2
  exit 2
fi

"$python_bin" -m scripts.build_smoke_model "$out/model"
for method in sft dpo grpo; do
  "$python_bin" -m legal_rl.post_train --config "configs/training/$method.yaml" \
    --model-config configs/models/gemma4_e4b.yaml --model "$out/model" --data "data/mock/$method.jsonl" --output "$out/$method" \
    --device "$device" --mixed-precision "$mixed_precision" --steps 2
  for milestone in 000 025 050 100; do
    "$python_bin" -m legal_rl.rollouts --mechanism --checkpoint "$out/$method/checkpoint-$milestone" \
      --data data/mock/eval_test.jsonl --output "$out/$method/CCR-masked-$milestone.jsonl" \
      --device "$eval_device" --temperature 0 --max-new-tokens 32 --measure-points slots
  done
done

"$python_bin" - "$out" "$device" <<'PY'
import json
from pathlib import Path
import sys

from legal_rl.common import read_jsonl

root = Path(sys.argv[1])
device = sys.argv[2]
for method in ('sft', 'dpo', 'grpo'):
    output = root / method
    expected = {'000': 0, '025': 1, '050': 1, '100': 2}
    for percent, step in expected.items():
        checkpoint = output / f'checkpoint-{percent}'
        manifest = json.loads((checkpoint / 'checkpoint.json').read_text())
        budget = json.loads((checkpoint / 'budget.json').read_text())
        assert manifest['completed_steps'] == budget['optimizer_steps'] == step, (method, percent)
        assert budget['num_train_samples'] == step and (budget['optimized_tokens'] > 0) == bool(step)
        assert (budget['generated_tokens'] > 0) == (method == 'grpo' and bool(step))
        for key in ('gpu_wall_time_sec', 'peak_vram_gb'):
            if device == 'cuda':
                assert budget[key] is not None and budget[key] >= 0, (method, percent, key)
            else:
                assert budget[key] is None, (method, percent, key)
        rows = read_jsonl(output / f'CCR-masked-{percent}.jsonl')
        assert len(rows) == 8
        for row in rows:
            assert row['eci_status'] == row['ccr_status'] == 'ok', (method, percent, row)
            assert row['eci'] in (0, 1) and row['trajectory_len'] > 0 and row['slot_count'] == 3
            assert len(row['p0']) == len(row['labels'])
            assert row['curve'][0]['t'] == row['curve'][0]['d'] == 0
            assert row['curve'][-1]['t'] == row['trajectory_len']
            assert abs(row['ccr_auc'] - row['ccr_mean'] * row['trajectory_len']) < 1e-12
            for point in row['curve']:
                for name in ('p_full', 'p_blocked'):
                    assert abs(sum(point[name]) - 1) < 1e-10
rollouts = read_jsonl(root / 'grpo' / 'train-rank0.jsonl')
assert all(row['valid_ratio'] > 0 for row in rollouts), rollouts
assert any(row['reward_std'] > 0 for row in rollouts), rollouts
assert all(row['grpo_micro_batch_size'] == 1 for row in rollouts), rollouts
print(f'{device.upper()} smoke passed: {root}')
PY
