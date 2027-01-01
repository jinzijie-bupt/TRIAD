#!/usr/bin/env bash
# RL stage: GRPO from the SFT checkpoint, 400 steps on 4 GPUs (train/configs/rl.yaml).
#
#   TRIAD_SFT_MODEL   merged checkpoint of train/sft.sh
#   TRIAD_RL_TRAIN    RL prompts (jsonl)
#   TRIAD_RL_VAL      any small jsonl in the same format (validation is off)
#   TRIAD_VIDEO_ROOT  directory with activitynet/, charades/ and qvhighlights/
#   TRIAD_RL_OUT      output directory, one checkpoint every 50 steps
# Optional: ORARL_DIR, PYTHON_BIN. Extra key=value arguments override the config, e.g. trainer.max_steps=10.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ORARL_DIR="${ORARL_DIR:-${HERE}/_build/orarl}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
for v in TRIAD_SFT_MODEL TRIAD_RL_TRAIN TRIAD_RL_VAL TRIAD_VIDEO_ROOT TRIAD_RL_OUT; do
  [[ -n "${!v:-}" ]] || { echo "ERROR: set ${v}" >&2; exit 2; }
done
[[ -f "${ORARL_DIR}/verl/utils/source_sampling.py" ]] ||
  { echo "ERROR: run train/setup_orarl.sh first" >&2; exit 2; }
export TRIAD_PROMPT_TEMPLATE="${HERE}/configs/prompt_passthrough.jinja"

# Dataset shares. Inside ActivityNet, windows shorter than 10% of the video are drawn twice as often.
export VERL_SOURCE_SAMPLE_WEIGHTS=1
export VERL_SOURCE_SAMPLE_ALPHA='{"anet":0.34,"sta":0.33,"qvh":0.33}'
# Frame timestamps = original frame index / original fps, as at evaluation time.
export VERL_VIDEO_TS_FIX=1
# Take the old log-probs from the first actor forward, and stop if visual tokens and features disagree.
export VERL_SKIP_OLD_LOGPROBS=1
export VERL_GUARD_VIDEO_MISMATCH=0
# Async scheduling sometimes hangs in vLLM 0.19.1.
export VERL_VLLM_ENGINE_KWARGS='{"async_scheduling": false}'
export ORARL_DECORD_THREADS="${ORARL_DECORD_THREADS:-2}"

mkdir -p "${TRIAD_RL_OUT}"
cd "${ORARL_DIR}"
export PYTHONPATH="${ORARL_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON_BIN}" -m verl.trainer.main config="${HERE}/configs/rl.yaml" "$@"
