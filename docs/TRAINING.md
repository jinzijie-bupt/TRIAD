# Training

Qwen3-VL-8B on 4 GPUs, in four steps. Each step starts from the merged checkpoint of the one before.

```sh
bash train/setup_orarl.sh      # clones OraRL and applies our patch
export TRIAD_VIDEO_ROOT=<videos>
D=$PWD                         # the scripts need absolute paths

# 1. SFT on ground-truth intervals, 603 steps
TRIAD_BASE_MODEL=<Qwen3-VL-8B-Instruct> TRIAD_SFT_TRAIN=$D/sft.jsonl TRIAD_SFT_OUT=$D/runs/sft bash train/sft.sh
bash train/export.sh $D/runs/sft/global_step_603/actor <Qwen3-VL-8B-Instruct>
SFT=$D/runs/sft/global_step_603/actor/huggingface

# 2. RL with the IoU reward, 400 steps. The result is the RL start, R
head -n 16 rl.jsonl > rl_val.jsonl   # required by the trainer, not evaluated
TRIAD_SFT_MODEL=$SFT TRIAD_RL_TRAIN=$D/rl.jsonl TRIAD_RL_VAL=$D/rl_val.jsonl TRIAD_RL_OUT=$D/runs/rl bash train/rl.sh
bash train/export.sh $D/runs/rl/global_step_400/actor $SFT
R=$D/runs/rl/global_step_400/actor/huggingface

# 3. SFT on the soft targets, 353 steps
TRIAD_R_MODEL=$R TRIAD_SFT_TRAIN=$D/soft.jsonl TRIAD_SFT_OUT=$D/runs/soft bash train/soft_target_sft.sh
bash train/export.sh $D/runs/soft/global_step_353/actor $R

# 4. average the two models (CPU)
python train/average_weights.py $R $D/runs/soft/global_step_353/actor/huggingface runs/triad --alpha 0.5
```

For the environment, follow `docs/environment.md` in OraRL; we used vLLM 0.19.1. Settings are in `train/configs/`, and extra `key=value` arguments override them. `bash train/sft.sh sft.dry_run=true` checks the data on a CPU.

## Data

Put the videos in `<videos>/activitynet/`, `<videos>/charades/` and `<videos>/qvhighlights/`.

The QVHighlights rows are in [TRIAD-data](https://huggingface.co/datasets/jinzijie-bupt/TRIAD-data) under `train/qvhighlights/`: `sft`, `rl_prompts`, `soft_targets_8b` and `soft_targets_4b`, each as `.jsonl.gz`. We do not distribute the ActivityNet Captions and Charades-STA rows. Download `train.json` of ActivityNet Captions, `charades_sta_train.txt` and `Charades_v1_train.csv`, then build them:

```sh
python data/prepare_data.py --anet train.json --out anet.jsonl
python data/prepare_data.py --charades charades_sta_train.txt --charades-csv Charades_v1_train.csv --out charades.jsonl
zcat qvhighlights/sft.jsonl.gz | cat - anet.jsonl charades.jsonl > sft.jsonl
zcat qvhighlights/rl_prompts.jsonl.gz | cat - anet.jsonl charades.jsonl > rl.jsonl
```

The soft-target stage also uses 800 ActivityNet and 400 Charades rows whose answer is the greedy answer of R. They keep the other two benchmarks from drifting.

```sh
python data/prepare_data.py --anet train.json --sample 800 --board anet_board.jsonl --out anet_800.jsonl
python scripts/eval_greedy.py run --preset anet --model $R --board anet_board.jsonl --video-root <videos> --out greedy_anet
python data/prepare_data.py --anet train.json --sample 800 --greedy greedy_anet/preds.shard*.jsonl --out anet_soft.jsonl
```

Do the same with `--charades`, `--sample 400` and `--preset charades`, then append both files to `soft_targets_8b`.

| Rows in our runs | QVHighlights | ActivityNet | Charades |
|---|---:|---:|---:|
| SFT | 8,024 | 54,723 | 14,459 |
| RL | 7,877 | 44,829 | 14,299 |
| Soft targets | 44,049 | 800 | 400 |

`prepare_data.py` writes one grounding row per annotated sentence. Our runs also had rows that choose between candidate intervals (7,563 ActivityNet and 2,388 Charades rows in SFT, and some in the other stages) and 9,743 SFT rows that ask several queries at once. The scripts for those rows, the extra sentence in our SFT prompts and the list of sampled soft-target rows are not released, so a rerun uses slightly different data.

## Variants in the paper

* **Seeds.** Put `SEED=1002` or `SEED=1003` before `train/soft_target_sft.sh`. The reported run used 1001.
* **Table 3, no highlight target.** Remove the rows with `mt_kind` equal to `hd`, which leaves 13,422 `p1` and `set` rows, and add `sft.max_steps=353`.
* **Table 3, other highlight targets.** Build the `hd` rows with the functions in `triad/targets.py`. This table starts from a second RL run, so its TRIAD row differs from Table 1.
* **Table S6, from the SFT checkpoint.** Run steps 3 and 4 with the SFT checkpoint instead of R, and take the `p1` answers from its greedy output.

## Changes to OraRL

The RL stage is the GRPO recipe of [OraRL](https://github.com/HVision-NKU/OraRL) at commit `e1ec91f`. Both SFT stages use the same trainer: `train/sft/sft_trainer.py` gives each prompt one fixed answer, and the policy loss then equals the weighted cross entropy of that answer. `train/orarl_e1ec91f.patch` contains our changes:

| File | Change |
|---|---|
| `verl/utils/source_sampling.py` (new) | RL sampling with shares of 0.34 ActivityNet, 0.33 Charades and 0.33 QVHighlights. ActivityNet windows shorter than 10% of the video count twice |
| `verl/utils/video_block_sampler.py` (new) | SFT sampling that keeps up to 8 rows of one video together |
| `verl/utils/multimodal_contract.py` | Frame timestamps are original frame index / original fps, the same as at test time |
| `orarl/rewards/adapters/temporal_grounding_mq.py` (new) | Targets for SFT rows with several queries |
| `verl/trainer/data_loader.py`, `orarl/rewards/router.py`, `orarl/rewards/adapters/__init__.py` | Connect the new modules |
| `verl/utils/dataset.py` | Retries a failed video decode and limits decoding threads |
| `verl/workers/rollout/vllm_rollout_spmd.py` | Extra vLLM arguments; we turn asynchronous scheduling off |
| `verl/workers/reward/function.py`, `verl/trainer/ray_trainer.py`, `verl/utils/logger/logger.py` | Reward and IoU per dataset in the log |
| `verl/protocol.py` | Fixes a crash when list columns have different lengths |

Our runs also used packing and fused kernels for speed. They are not part of the patch, so the released trainer is slower and matches our runs up to batching and floating-point effects.
