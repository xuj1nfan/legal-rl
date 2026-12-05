#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
runtime="$repo_root/runs/lexeval-qwen/runtime-py311"
cd -- "$repo_root"
export PYTHONPATH="$runtime${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
exec "${QWEN_DPO_PYTHON:-$HOME/models/.venv/bin/python}" -B -m scripts.run_qwen_dpo --wait-for-sft "$@"
