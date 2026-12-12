#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
runtime="$repo_root/runs/lexeval-qwen/runtime-py311"
cd -- "$repo_root"
export PYTHONPATH="$runtime${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
module=scripts.run_qwen_ceq
case "${1:-}" in
    codex-backfill) module=scripts.run_qwen_ceq_codex; shift ;;
    batch-backfill) module=scripts.batch_qwen_ceq_backfill; shift ;;
    validate) module=scripts.validate_qwen_ceq; shift ;;
    analyze-length) module=scripts.analyze_qwen_ceq_lengths; shift ;;
esac
exec "${QWEN_CEQ_PYTHON:-$HOME/models/.venv/bin/python}" -B -m "$module" "$@"
