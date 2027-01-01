# Reading interval probabilities

A grounding model writes its answer digit by digit, so every interval `[S, E]` has a probability. `scripts/read_maps.py` walks the digit tokens after `<answer>` and saves these probabilities as a map, a list of weighted intervals. `scripts/post_maps.py` turns maps into answers:

| Answer | Instruction | Rule |
|---|---|---|
| Best interval (R@1) | recall | The interval with the highest expected IoU score under the map (`triad/mbr.py`) |
| Ranked list (mAP) | recall and set | Starts with the best interval, then adds the interval with the most expected new hits (`triad/joint_list.py`) |
| Highlight score (HD) | highlight | For each 2 s clip, the total weight of the intervals that cover it (`triad/hd.py`) |

## QVHighlights in three commands

```sh
TAIL='Provide the start and end times (in seconds) in the format "start time to end time" within <answer> </answer> tags. Example: <answer> 12 to 18 </answer>'
P1='To accurately pinpoint the event "{query}" in the video, determine the precise time period of the event. '"$TAIL"
PSET='The event "{query}" may occur in several separate time periods of the video; determine the precise time period of any one of them. '"$TAIL"
PHD='Find the highlight of the video for this query "{query}": give the time span where the video matches the query most strongly. '"$TAIL"

# 1. the three maps, in one pass
python scripts/read_maps.py --reader tree --model jinzijie-bupt/TRIAD-8B --board qvh_val.jsonl \
    --instruction "$P1" --out maps/p1 --extra-map maps/pset "$PSET" --extra-map maps/phd "$PHD"
# 2. answers and metrics (CPU)
python scripts/post_maps.py --board qvh --p1 maps/p1 --pset maps/pset --phd maps/phd \
    --gt highlight_val_release.jsonl --out results/qvh --official-dir moment_detr
# 3. paired confidence interval against another run
python scripts/paired_bootstrap.py results/qvh/hd_submission.jsonl other/hd_submission.jsonl --gt highlight_val_release.jsonl
```

The board has one JSON object per line with `vid`, `video` (path), `query`, `duration`, and optionally `qid` and `gt`. The official QVHighlights annotations work once you add `video` to each row. `--official-dir` is a folder that contains `standalone_eval/` from [moment_detr](https://github.com/jayleicn/moment_detr), which also needs scikit-learn.

Use `--shard-index i --num-shards n` to split a board over GPUs. An interrupted run continues where it stopped.

To reproduce our QVHighlights numbers, read the original videos in [TimeLens-Bench](https://huggingface.co/datasets/TencentARC/TimeLens-Bench) (`video_shards/qvhighlights`). Copies re-encoded at 3 fps or 480p contain different frames and give different maps.

## Output files

| File | Content |
|---|---|
| `r1_mbr_grid.jsonl` | Best interval, on a grid of whole seconds |
| `joint_list.jsonl` | Ranked list in the official format. Its first interval is the best interval |
| `hd_submission.jsonl` | Highlight scores in the official format |
| `submission.jsonl` | Ranked list and highlight scores in one file, for the test server |
| `per_query.jsonl`, `metrics.json` | Scores per query and overall |
| `r1_mbr_raw.jsonl`, `r1_mode.jsonl` | Best interval without the grid, and the most probable interval |

With `--board charades` or `--board anet`, only `--p1` is needed. The files are `picks.jsonl` (best interval in `mbr_u4`) and `metrics.json`.

**Check the query count.** `post_maps.py` scores only queries whose maps were read successfully. A failed query is left out and does not count as a miss. Before comparing numbers, check that the evaluated count equals the size of the board: `n` and `n_gt` in `metrics.json` for QVHighlights, `queries_scored` and `rows` for the other two.

## Parameters

| Flag | Default | Meaning |
|---|---|---|
| `--eps` | 1e-6 | Do not expand a prefix with less probability than this |
| `--m-max` | 40 | Expand the ends of at most this many starts |
| `--cover` | 0.99 | Stop adding starts once they hold this much probability |
| `--topk` | 20 | Next-token probabilities requested per prefix |
| `--max-dec` | 2 | Decimals per number |
| `--bin-from`, `--end-rep1` | 2, 1 | Below the first decimal, follow only the most probable digit. Use 0, 0 to follow all of them |
| `--long-s` | 300 | Beyond this length in seconds, integer ends use a 2 s grid. Our ActivityNet run used 100000, which turns it off |
| `--total-tokens` | 14336 | Visual tokens per video |

| Benchmark | `--fps` | `--max-frames` |
|---|---:|---:|
| QVHighlights, QV-M², TVSum | 2 | 320 |
| Charades-STA | 4 | 160 |
| ActivityNet Captions | 2 | 768 |

Each map row stores entries `[s, e, p, p_exact]`. `p` is the weight of the entry and `p_exact` the probability of its exact string; they differ when digits below the first decimal were grouped. The entries and the pruned probability recorded in the same row sum to 1.

## Two readers, same maps

`--reader tree` is for Qwen3-VL. It encodes the video once, keeps the key-value cache, and scores many prefixes per forward pass. It uses vLLM's flash-attention kernel; `--attn torch` runs without vLLM but is slower. The default reader sends every prefix to vLLM as its own request and works for any model vLLM serves.

| Flag (tree reader) | Default | Meaning |
|---|---|---|
| `--videos-in-flight` | 2 | Videos read together |
| `--group-by-video` | 0 | 1 shares one encoding between all queries of a video |
| `--gpu-mem-util` | 0.45 | Memory share of one process; the default fits two processes per GPU |
| `--selfcheck N` | 0 | Compare N prefixes with a plain forward pass |

On an H100 the 8B model takes 5.3 s per QVHighlights query for three maps and 3.2 s for the recall map alone (2.2 s with `--eps 1e-4`). Greedy decoding takes 0.85 s and 16 sampled answers 2.6 s.

If vLLM fails to start with a `CXXABI` or `libstdc++` error, run `export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6"` first.

## Reading other models

`scripts/read_maps_template.py` reads any answer of the form `<prefix> S <separator> E <end>`. For TimeLens-8B, which writes "The event happens in 3 - 7 seconds", there is a preset:

```sh
python scripts/read_maps_template.py --preset timelens8b --model TencentARC/TimeLens-8B --board qvh_val.jsonl --out maps/tl8
python scripts/check_greedy_top.py "maps/tl8/preds.shard*.jsonl"
python scripts/post_maps.py --board qvh --p1 maps/tl8 --pset maps/tl8 --phd maps/tl8 \
    --gt highlight_val_release.jsonl --out results/tl8 --official-dir moment_detr
```

For your own model, spell the format out:

```sh
python scripts/read_maps_template.py --model <model> --board qvh_val.jsonl --out maps/mine --limit 60 \
    --instruction "<prompt with {query}>" --prefix "The event happens in " --sep " - " --end " seconds"
```

* `--free-end 1` replaces `--end` when the text after the second number varies.
* `--anchor greedy` is for models whose opening words vary. It decodes greedily first and reuses the words before the first number.
* `--frames qwen_vl_utils` samples and resizes frames as qwen-vl-utils does. `--frames uniform` leaves resizing to the processor.

Start with `--limit 60` and run `check_greedy_top.py`. It passes when the greedy answer is in the map for at least 90% of the queries and ranks first for at least 80%. If it fails, the prompt or the answer format is probably wrong.

The model must meet three conditions:

1. Every digit and `.` is a single token, and the separator is one token plus a space. The script stops with an error otherwise. Tokenizers that merge digits are not supported.
2. The server returns the top 20 next-token log-probabilities.
3. The model is trained for grounding. Without that, the probability is spread over other text.

For models built on Qwen2.5-VL, also check how your vLLM and transformers versions encode video time. TimeLens-8B has its own license, which allows academic use only. None of its code is included here. `--parser timelens_official` uses the original parser if you have TimeLens installed.

## Training targets

`triad/targets.py` builds the targets of Fig. 6 and Table 3 from a QVHighlights annotation: `level` (TRIAD), `fifo`, `clip`, `flat` and `set` in `TARGETS`, plus `shuf_targets` and `text_score_target`. Each target is a list of `(start, end, weight)`, and the weights of one query sum to 1.

`scripts/climb.py` computes the released mass, climb and margin of Sec. 3.2 and 4.3:

```sh
python scripts/climb.py highlight_val_release.jsonl "maps/phd/preds.shard*.jsonl" climb.tsv
```
