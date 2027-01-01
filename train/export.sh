#!/usr/bin/env bash
# Merge the FSDP shards of one saved step into a Hugging Face checkpoint (OraRL's scripts/model_merger.py).
#   bash train/export.sh <run dir>/global_step_<N>/actor <model the run started from>
# The merged model is written to <run dir>/global_step_<N>/actor/huggingface. The vision tower and merger are frozen in
# every stage, so their weights are taken from the starting model (--base_model_path).
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ORARL_DIR="${ORARL_DIR:-${HERE}/_build/orarl}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
[[ $# -eq 2 ]] || { echo "usage: $0 <global_step_N/actor dir> <starting model dir>" >&2; exit 2; }
cd "${ORARL_DIR}"
exec "${PYTHON_BIN}" scripts/model_merger.py --local_dir "$1" --base_model_path "$2"
