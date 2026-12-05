#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if (( $# == 0 )); then
  set -- run
fi
exec python3 "$repo_root/scripts/run_slja_qwen.py" \
  --data "$repo_root/runs/lexeval-v1/data" --output "$repo_root/runs/lexeval-qwen" \
  --wait-for-pipeline "$repo_root/runs/slja-qwen/pipeline.json" "$@"
