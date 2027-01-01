# TRIAD: Training and Reading Interval Answer Distributions for Moment Retrieval and Highlight Detection

[Zijie Jin](https://jinzijie-bupt.github.io/)<sup>1</sup>, Shuai Zhao<sup>1,†</sup>, Haoran Tao<sup>2</sup>, Chaomin Huang<sup>3</sup>

<sup>1</sup>Beijing University of Posts and Telecommunications · <sup>2</sup>Institute of Automation, Chinese Academy of Sciences · <sup>3</sup>Peking University · <sup>†</sup>Corresponding author

[jinzijie@bupt.edu.cn](mailto:jinzijie@bupt.edu.cn) · [zhaoshuaiby@bupt.edu.cn](mailto:zhaoshuaiby@bupt.edu.cn)

[![Paper](https://img.shields.io/badge/arXiv-ARXIV_ID-b31b1b)](https://arxiv.org/abs/ARXIV_ID)
[![Homepage](https://img.shields.io/badge/Homepage-Project-1a73e8)](https://jinzijie-bupt.github.io/TRIAD/)
[![Models](https://img.shields.io/badge/Hugging%20Face-Models-ffcc4d)](https://huggingface.co/collections/jinzijie-bupt/triad-6b377bb17c7db7e17820f0a5)
[![Data](https://img.shields.io/badge/Hugging%20Face-Data-ffcc4d)](https://huggingface.co/datasets/jinzijie-bupt/TRIAD-data)
[![License](https://img.shields.io/badge/Code-Apache%202.0-blue)](LICENSE)

<p align="center"><img src="docs/static/teaser.png" width="100%" alt="One query, three questions. The RL model puts one flat block on a window, TRIAD builds a stack of intervals."></p>

Ask a video language model when something happens and it writes one interval, such as "32 to 42". That is enough for one question. It is not enough to list every time the event happens, or to say which clips are worth watching.

The model writes those times digit by digit, so every interval it could have written has a probability. TRIAD trains this distribution toward one target for each question and reads all three answers from it: the best moment, a ranked list of moments, and a highlight score for every 2 seconds.

## Results

QVHighlights test, in %. "RL start" is the model TRIAD continues from, read in the same way.

| | R@0.5 | R@0.7 | mAP | HD mAP | HIT@1 |
|---|---:|---:|---:|---:|---:|
| RL start, 8B | 81.19 | 66.80 | 60.34 | 44.25 | 72.89 |
| **TRIAD, 8B** | **81.71** | **67.64** | **64.56** | **46.89** | **77.63** |
| RL start, 4B | 81.52 | 66.47 | 60.92 | 44.49 | 73.67 |
| **TRIAD, 4B** | **82.36** | **67.44** | **65.19** | **46.61** | **77.82** |

On QV-M², where most queries have several moments, the 8B model goes from 32.54 to 42.11 mAP without training on its annotations.

## Installation

```sh
git clone https://github.com/jinzijie-bupt/TRIAD
cd TRIAD
pip install -r requirements.txt
```

You need one CUDA GPU. If vLLM is installed, the code uses its flash-attention kernel. Otherwise it runs on plain PyTorch attention, which is slower.

## Quick start

```sh
python demo.py whale.mp4 "A humpback whale leaps out of the water" --plot whale.png
```

```
best:     32 - 42 s
ranked:
  1. 32 - 42 s
  2. 76 - 84 s
  3. 32 - 48 s
  4. 54 - 60 s
  5. 106 - 116 s
```

The whale in this 150 s clip leaps three times close to the camera and once far away, and the list reaches all four. The demo also prints the highlight score of every clip. It samples 2 frames per second and at most 320 frames, as in our QVHighlights runs. `--json` saves the result and `--model` takes another checkpoint.

## Models

| Checkpoint | Backbone | License |
|---|---|---|
| [TRIAD-8B](https://huggingface.co/jinzijie-bupt/TRIAD-8B) | Qwen3-VL-8B | Apache-2.0 |
| [TRIAD-4B](https://huggingface.co/jinzijie-bupt/TRIAD-4B) | Qwen3-VL-4B | Apache-2.0 |
| [TRIAD-TimeLens-8B](https://huggingface.co/jinzijie-bupt/TRIAD-TimeLens-8B) | TimeLens-8B | TimeLens (academic use, not in the EU) |
| [TRIAD-8B-RL-start](https://huggingface.co/jinzijie-bupt/TRIAD-8B-RL-start) | Qwen3-VL-8B | Apache-2.0 |
| [TRIAD-4B-RL-start](https://huggingface.co/jinzijie-bupt/TRIAD-4B-RL-start) | Qwen3-VL-4B | Apache-2.0 |
| [TRIAD-TimeLens-8B-RL-start](https://huggingface.co/jinzijie-bupt/TRIAD-TimeLens-8B-RL-start) | TimeLens-8B | TimeLens (academic use, not in the EU) |

## Reading your own model

The readout also works on models we did not train, as long as they write the interval as text. It adds 6.0 and 7.5 mAP to the greedy answers of two public models without changing their weights. [docs/READOUT.md](docs/READOUT.md) shows how to add an answer format.

## Data

The [dataset](https://huggingface.co/datasets/jinzijie-bupt/TRIAD-data) has the predictions and interval probabilities behind the main tables, and our QVHighlights training files. For ActivityNet Captions, Charades-STA and QV-M² it has predictions only. Get the annotations from their authors and run the scripts in `data/`.

We do not distribute videos:
[QVHighlights](https://github.com/jayleicn/moment_detr),
[Charades](https://prior.allenai.org/projects/charades) with [Charades-STA](https://github.com/jiyanggao/TALL),
[ActivityNet Captions](https://cs.stanford.edu/people/ranjaykrishna/densevid/),
[QV-M²](https://github.com/Zhuo-Cao/QV-M2),
[TVSum](https://github.com/yalesong/tvsum).
To match our QVHighlights numbers, use the copies in [TimeLens-Bench](https://huggingface.co/datasets/TencentARC/TimeLens-Bench). Re-encoded videos give different frames and visibly different probabilities.

## Training and evaluation

[docs/TRAINING.md](docs/TRAINING.md) covers the four steps: supervised fine-tuning, RL with an IoU reward, soft targets, and averaging the last two models. [docs/EVALUATION.md](docs/EVALUATION.md) lists the command behind each table.

## Code layout

```
demo.py     one video, one query
triad/      interval probabilities, soft targets and the three readouts
scripts/    read a benchmark, score it, bootstrap intervals
train/      training scripts and our patch for OraRL
data/       build training rows from the official annotations
tests/
docs/
```

Run the tests on a CPU with `python -m unittest discover tests`.

## License

The code is under [Apache-2.0](LICENSE). Models and data keep the terms of what they are built on, as listed above and on the dataset page.

## Acknowledgements

Training uses [OraRL](https://arxiv.org/abs/2608.20492). We thank the authors of Qwen3-VL, TimeLens and QVHighlights for their models and data.

## Citation

```bibtex
@article{jin2027triad,
  title   = {{TRIAD}: Training and Reading Interval Answer Distributions for Moment Retrieval and Highlight Detection},
  author  = {Jin, Zijie and Zhao, Shuai and Tao, Haoran and Huang, Chaomin},
  journal = {arXiv preprint arXiv:ARXIV_ID},
  year    = {2027}
}
```
