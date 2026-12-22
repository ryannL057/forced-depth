# Forced-Depth Accuracy Can Reverse the Verdict on Training Changes in Looped Models

Ruian Lei (University of Electronic Science and Technology of China) and Zenglin Xu (Fudan University) · ICAART 2027

[Paper](paper/paper.pdf) · [Supplement](paper/supplement.pdf) · [Data](data/README.md) · [Training code](training/README.md) · [Evaluation protocol](protocol/PROTOCOL_FROZEN_HELDOUT_20261116.md) · [Check your own model](#check-your-own-model) · [Citation](#citation)

Our maze solver is a Continuous Thought Machine (CTM). It proposes a route after every update, or tick. Moving the training loss to later ticks helped it keep correct routes for longer. On 3,000 held-out mazes, this raised accuracy at tick 400 by 75.6 percentage points. When each model could return an earlier route using a rule chosen on validation mazes, the same training change lowered accuracy by 1.4 points.

![Held-out accuracy against depth for the maze CTM, the parity CTM, Ouro-1.4B and Ouro-2.6B](paper/figure-1.png)

Curves show mean held-out accuracy at each depth, with the range across seeds shaded. The dashed vertical line marks the original training depth. The arrow at the dotted line shows the gain from late supervision at the forced depth *T*. Each dot shows how far a selected policy runs and how often it returns a correct answer for one training seed.

This repository holds the per-item outputs and analysis code behind the paper's held-out results, the protocol fixed before the held-out run, the fine-tuning code for the Ouro models, and a guide to running the paper's diagnostic on your own model.

## Reproduce the results

To score the saved outputs on a CPU, run these commands from the repository root with Python 3.9 or later.

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

In a few seconds, the script recovers the frozen policy choices from the validation data and checks the held-out results against the paper's numerical record.

```text
Held-out accuracy differences in percentage points (95% intervals)
Training change                              Forced depth        Selected policy
Mazes, late vs early                 +75.6 [+73.1, +78.2]      -1.4 [-2.2, -0.6]
Parity, late vs early                +84.4 [+61.0, +97.0]    -15.3 [-38.7, -2.7]
Ouro-1.4B, late vs early             +39.6 [+35.2, +44.0]      +0.1 [-1.9, +2.0]
Ouro-2.6B, late vs early              +11.8 [+8.1, +15.6]      -0.4 [-2.1, +1.2]
Ouro-1.4B, early vs unmodified        -11.1 [-16.2, -6.0]     +9.6 [+6.5, +12.8]
```

For each of the first four comparisons, we fine-tuned a checkpoint twice, with supervision in its original position or later in the run. The last row compares early-supervised Ouro-1.4B with its unmodified checkpoint.

`python reproduce.py --full` recomputes and checks all five JSON records against `paper/results/`, then writes the table rows and figures to `output/`. It takes two to three minutes. To redraw just Figure 1 and Figure S1 from the saved estimates, run `python reproduce.py --figures`.

`reproduce.py` and the examples were tested with Python 3.9.21, NumPy 1.24.0 and Matplotlib 3.6.3, and with Python 3.12.13, NumPy 2.5.5 and Matplotlib 3.11.2.

## Check your own model

How much accuracy could a different output policy recover? Section 3.6 of the paper answers with two gaps, measured on one trained model and its validation items before a second model is trained. This example measures both for the unmodified CTM on 1,000 validation mazes. Run it from the repository root.

```python
import numpy as np

with np.load("data/validation/mazes.npz") as run:
    correct = run["base_correct"][0]  # items × ticks, starting at tick 1
    column = run["policy_names"].tolist().index("history@75")
    read_tick = run["base_read_depth"][0, :, column]

depth = 400
at_depth = correct[:, depth - 1].mean()
by_depth = correct[:, :depth].any(axis=1).mean()
by_end = correct.any(axis=1).mean()
returned = correct[np.arange(len(correct)), read_tick - 1].mean()

print(f"Drift gap D({depth}) = {100 * (by_depth - at_depth):.1f} percentage points")
print(f"Readout headroom H = {100 * (by_end - returned):.1f} percentage points")
```

The *drift gap* is 83.0 percentage points. By tick 400, the model has produced a correct route for 978 mazes and is still correct on 148. Those 830 mazes are the most that any policy stopping by tick 400 could recover over reading tick 400 itself.

The *readout headroom* is 1.5 percentage points. Across all 800 ticks the model finds 978 solutions, and its policy returns 963. A training change can add at most 15 solves on these items unless it increases coverage.

To check another model, supply a correctness array with one row per validation item and one column per depth. Set `read_tick` to the one-based depth of the answer your policy returns for each item, and `depth` to the fixed depth you want to score. A drift gap near zero means few answers are lost by that depth, so forced-depth accuracy tracks what the model finds. A large one means a forced-depth gain can come from losing fewer answers rather than finding more. Either way, report coverage and policy accuracy alongside forced-depth accuracy.

## What is in this repository

Reproducing the results runs no model and needs no GPU, because `reproduce.py` scores the eight trace files in `data/`. The 26 checkpoints that produced them are identified by SHA-256 in `protocol/CHECKPOINTS.sha256`. Their training configurations are given in Section 2.2 and Table 1 of the paper and in the supplement. To train the Ouro models yourself or to score the paper's 12 Ouro adapters, see [`training/`](training/README.md).

| Path | Contents |
| --- | --- |
| `reproduce.py`, `analysis/` | Scoring, bootstrap intervals, tables and figures |
| `data/` | Per-item evaluation traces for validation and held-out items, and the archive of the earlier validation study ([layout](data/README.md)) |
| `training/` | LoRA fine-tuning and per-loop evaluation for the Ouro models ([commands](training/README.md)) |
| `protocol/` | Held-out protocol, frozen policies and checkpoint hashes, fixed on 16 November 2026 before any held-out item was evaluated |
| `paper/` | Paper, supplement, Figure 1 and the result records that the script checks against |
| [examples/one_maze.ipynb](examples/one_maze.ipynb) | Follow one maze through 800 ticks, or open the notebook in Jupyter to try another |

## Citation

If you use the traces, the analysis code or the diagnostic, please cite the paper.

```bibtex
@inproceedings{lei2027forced,
  title     = {Forced-Depth Accuracy Can Reverse the Verdict on Training Changes in Looped Models},
  author    = {Lei, Ruian and Xu, Zenglin},
  booktitle = {Proceedings of the 19th International Conference on Agents and Artificial Intelligence (ICAART)},
  publisher = {SciTePress},
  year      = {2027}
}
```

[`CITATION.cff`](CITATION.cff) holds the same reference for GitHub's "Cite this repository" button.

## License and credits

The code, the eight per-item trace files and the Ouro adapters are released under the [Apache 2.0 license](LICENSE). The archive of the earlier study includes the upstream license for its CTM source snapshots.

The maze model starts from Sakana AI's [Continuous Thought Machines](https://github.com/SakanaAI/continuous-thought-machines) checkpoint, and the Ouro comparisons start from the public [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) and [Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B) models, fine-tuned and evaluated on [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc). We trained the parity CTM from scratch on generated sequences.

Questions and bug reports are welcome as GitHub issues.
