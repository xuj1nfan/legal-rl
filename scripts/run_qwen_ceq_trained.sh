#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$script_dir/run_qwen_ceq.sh" run \
    --prepared runs/qwen-ceq/formal-a \
    --reviews runs/qwen-ceq/formal-a/codex-backfill/accepted.jsonl \
    --output runs/qwen-ceq/run-formal-a-trained \
    --methods sft dpo grpo \
    --max-tok-diff 3 --gpus 0,1,2,3 "$@"
