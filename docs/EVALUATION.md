# Evaluation

Run every command from the repository root. Table and figure numbers are those of the paper.

| Result | Script |
|---|---|
| Table 1, QVHighlights val and test | `scripts/read_maps.py`, then `scripts/post_maps.py` ([commands](READOUT.md#qvhighlights-in-three-commands)) |
| Table 1, QV-M² test | The same two scripts on the QV-M² queries, recall and set maps |
| Tables 1 and S18, paired intervals | `scripts/paired_bootstrap.py` |
| Table 2, Charades-STA | `scripts/read_maps.py`, then `scripts/post_maps.py --board charades` |
| Table 2, ActivityNet Captions (ours) | `data/anet_board.py`, then `scripts/eval_greedy.py` |
| Table 3 and Fig. 6 | `triad/targets.py` and `train/` ([TRAINING.md](TRAINING.md)), then the QVHighlights commands |
| Table 4, released models | `scripts/read_maps_template.py` ([other models](READOUT.md#reading-other-models)) |
| Tables S9 and S10, cost | `scripts/read_maps.py --reader tree` |
| Table S22, greedy decoding | `scripts/eval_greedy.py` |
| Table S23, TVSum | `scripts/tvsum_board.py`, then `scripts/tvsum_eval.py` |

The other appendix tables break down the same maps and have no script of their own.

## Charades-STA

```sh
python scripts/read_maps.py --reader tree --model jinzijie-bupt/TRIAD-8B --board charades_test.jsonl \
    --fps 4 --max-frames 160 --out maps/charades
python scripts/post_maps.py --board charades --p1 maps/charades --out results/charades
```

The default instruction is the recall one. Each board row has `vid`, `video`, `query`, `duration` and `gt`. Many queries share a video, and `--group-by-video 1` then encodes it once.

## ActivityNet Captions

```sh
python data/anet_board.py --anno val_2.json --out anet_val2.jsonl
python scripts/eval_greedy.py run --preset anet --model <model> --board anet_val2.jsonl --video-root <videos> --out results/anet
python scripts/eval_greedy.py score --preds "results/anet/preds.shard*.jsonl" --board anet_val2.jsonl
```

The board has 17,031 queries on 4,885 videos. Answers are decoded greedily and rounded to whole seconds, with Python's round-half-to-even. An answer that cannot be parsed counts as a miss. `score` runs on a CPU, and `check` recomputes the frame sampling from the saved video sizes.

| Model | R@0.3 | R@0.5 | R@0.7 | mIoU |
|---|---:|---:|---:|---:|
| RL start, 8B | 73.26 | 56.74 | 37.15 | 53.56 |
| TRIAD, 8B | 72.23 | 55.48 | 36.19 | 52.83 |
| RL start, 4B | 72.14 | 55.29 | 35.80 | 52.61 |
| TRIAD, 4B | 71.18 | 53.93 | 35.14 | 52.04 |

## TVSum

```sh
python scripts/tvsum_board.py --anno-dir <ydata-tvsum50-v1_1/data> --video-meta data/tvsum_video_meta.json \
    --out-board tvsum.jsonl --out-labels tvsum_labels.jsonl
python scripts/read_maps.py --reader tree --model jinzijie-bupt/TRIAD-8B --board tvsum.jsonl \
    --instruction "$P1" --out maps/tv_p1 --extra-map maps/tv_phd "$PHD"
python scripts/tvsum_eval.py --board tvsum.jsonl --labels tvsum_labels.jsonl --maps p1=maps/tv_p1 phd=maps/tv_phd --pairs phd:p1
```

`$P1` and `$PHD` are the instructions in [READOUT.md](READOUT.md#qvhighlights-in-three-commands), and the query is the video title. The labels match those distributed with QD-DETR and UniVTG on all 50 videos.

| Model | Instruction | Top-5 mAP |
|---|---|---:|
| TRIAD-8B | highlight | 57.03 |
| TRIAD-8B | recall | 47.11 |
| RL start, 8B | highlight | 49.27 |
| RL start, 8B | recall | 41.58 |

## From our released maps

[TRIAD-data](https://huggingface.co/datasets/jinzijie-bupt/TRIAD-data) has the maps, so these scores need no GPU. The QVHighlights files can be used directly. For the others, add the official annotations first:

```sh
python data/add_annotations.py charades --sta charades_sta_test.txt --csv Charades_v1_test.csv \
    --out restored triad_data/maps/charades/triad_8b_test_p1.jsonl.gz
python scripts/post_maps.py --board charades --p1 restored/triad_8b_test_p1.jsonl --out results/charades
```

## Paired confidence intervals

```sh
python scripts/paired_bootstrap.py runA/hd_submission.jsonl runB/hd_submission.jsonl \
    --gt highlight_val_release.jsonl --split-windows
```

The script resamples queries 10,000 times and prints the mean difference with its 95% interval. It also takes files with one `{"qid": ..., "AP": ...}` per line, for retrieval mAP.

## Tests

```sh
python -m unittest discover tests
```

They run on a CPU. Tests that need a package you do not have are skipped. The tests of the SFT loss need pytest, the training environment and the patched OraRL on `PYTHONPATH`:

```sh
PYTHONPATH=train/_build/orarl:train/sft python -m pytest train/sft/test_sft_utils.py
```
