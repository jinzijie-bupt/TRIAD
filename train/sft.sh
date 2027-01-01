#!/usr/bin/env bash
# First stage: SFT of Qwen3-VL-8B-Instruct, one epoch, 603 steps of 128 rows (train/configs/sft.yaml).
# train/export.sh turns the last checkpoint into the model that train/rl.sh starts from.
#
#   TRIAD_BASE_MODEL  Qwen3-VL-8B-Instruct
#   TRIAD_SFT_TRAIN   SFT rows (jsonl)
#   TRIAD_VIDEO_ROOT  directory with activitynet/, charades/ and qvhighlights/
#   TRIAD_SFT_OUT     output directory
# Optional: ORARL_DIR, PYTHON_BIN. Extra arguments go to the driver:
#   sft.dry_run=true   check every target, the schedule and some video paths on a CPU
#   sft.max_steps=5    short run
#   sft.resume=true    continue from the last full checkpoint
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ORARL_DIR="${ORARL_DIR:-${HERE}/_build/orarl}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
for v in TRIAD_BASE_MODEL TRIAD_SFT_TRAIN TRIAD_VIDEO_ROOT TRIAD_SFT_OUT; do
  [[ -n "${!v:-}" ]] || { echo "ERROR: set ${v}" >&2; exit 2; }
done
[[ -f "${ORARL_DIR}/verl/utils/video_block_sampler.py" ]] ||
  { echo "ERROR: run train/setup_orarl.sh first" >&2; exit 2; }
export TRIAD_INIT_MODEL="${TRIAD_BASE_MODEL}"
export TRIAD_PROMPT_TEMPLATE="${HERE}/configs/prompt_passthrough.jinja"

# Draw up to 8 rows of one video together. Videos are drawn with replacement: QVHighlights rows weigh 1.5, and
# ActivityNet windows shorter than 10% of the video count twice.
export VERL_VIDEO_BLOCK_K=8
export VERL_VIDEO_BLOCK_WEIGHTS=1
export VERL_SOURCE_SAMPLE_WEIGHTS=0
export VERL_VIDEO_TS_FIX=1
export VERL_SKIP_OLD_LOGPROBS=1
export VERL_GUARD_VIDEO_MISMATCH=0
export ORARL_DECORD_THREADS="${ORARL_DECORD_THREADS:-2}"

mkdir -p "${TRIAD_SFT_OUT}"
cd "${ORARL_DIR}"
export PYTHONPATH="${ORARL_DIR}:${HERE}/sft${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON_BIN}" "${HERE}/sft/sft_trainer.py" config="${HERE}/configs/sft.yaml" \
  sft.out_dir="${TRIAD_SFT_OUT}" sft.run_name=sft sft.seed=1001 sft.epochs=1 sft.global_batch=128 sft.loader_batch=16 \
  sft.lr=1e-5 sft.warmup_ratio=0.03 sft.max_response_length=1024 sft.eos_token_id=151645 "$@"
