#!/usr/bin/env bash
# Soft-target stage: one epoch from the RL model R, 353 steps of 128 rows (train/configs/sft.yaml). The loss of each
# row is multiplied by its column mt_w. TRIAD is the average of R and the result (train/average_weights.py).
#
#   TRIAD_R_MODEL     merged checkpoint of train/rl.sh
#   TRIAD_SFT_TRAIN   soft-target rows (jsonl)
#   TRIAD_VIDEO_ROOT  directory with activitynet/, charades/ and qvhighlights/
#   TRIAD_SFT_OUT     output directory
# Optional: SEED (default 1001), ORARL_DIR, PYTHON_BIN. Extra arguments as in train/sft.sh.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ORARL_DIR="${ORARL_DIR:-${HERE}/_build/orarl}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SEED="${SEED:-1001}"
for v in TRIAD_R_MODEL TRIAD_SFT_TRAIN TRIAD_VIDEO_ROOT TRIAD_SFT_OUT; do
  [[ -n "${!v:-}" ]] || { echo "ERROR: set ${v}" >&2; exit 2; }
done
[[ -f "${ORARL_DIR}/verl/utils/video_block_sampler.py" ]] ||
  { echo "ERROR: run train/setup_orarl.sh first" >&2; exit 2; }
export TRIAD_INIT_MODEL="${TRIAD_R_MODEL}"
export TRIAD_PROMPT_TEMPLATE="${HERE}/configs/prompt_passthrough.jinja"

# Draw up to 8 rows of one video together, each row at most once. The target weights enter the loss.
export VERL_VIDEO_BLOCK_K=8
export VERL_VIDEO_BLOCK_WEIGHTS=0
export VERL_SOURCE_SAMPLE_WEIGHTS=0
export VERL_VIDEO_TS_FIX=1
export VERL_SKIP_OLD_LOGPROBS=1
export VERL_GUARD_VIDEO_MISMATCH=0
export ORARL_DECORD_THREADS="${ORARL_DECORD_THREADS:-2}"

mkdir -p "${TRIAD_SFT_OUT}"
cd "${ORARL_DIR}"
export PYTHONPATH="${ORARL_DIR}:${HERE}/sft${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON_BIN}" "${HERE}/sft/sft_trainer.py" config="${HERE}/configs/sft.yaml" \
  sft.out_dir="${TRIAD_SFT_OUT}" sft.run_name=soft_target_sft sft.seed="${SEED}" sft.epochs=1 sft.global_batch=128 \
  sft.loader_batch=16 sft.lr=1e-5 sft.warmup_ratio=0.03 sft.max_response_length=1024 sft.eos_token_id=151645 \
  sft.row_weights=true "$@"
