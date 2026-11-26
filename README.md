# Forced-Depth Accuracy Can Reverse the Verdict on Training Changes in Looped Models

Ruian Lei and Zenglin Xu · ICAART 2027

[Paper](paper/paper.pdf) · [Supplement](paper/supplement.pdf) · [Data](data/README.md) · [Evaluation protocol](protocol/PROTOCOL_FROZEN_HELDOUT_20261116.md) · [Try the validation diagnostic](data/README.md#before-training-another-model)

Our maze solver is a Continuous Thought Machine (CTM). It proposes a route after every update, or tick. Moving the training loss to later ticks helped it keep correct routes for longer. On 3,000 held-out mazes, this raised accuracy at tick 400 by 75.6 percentage points. When each model could return an earlier route using a rule chosen on validation mazes, the same training change lowered accuracy by 1.4 points.

![Held-out accuracy against depth for the maze CTM, the parity CTM, Ouro-1.4B and Ouro-2.6B](paper/figure-1.png)

Curves show mean held-out accuracy at each depth, with the range across seeds shaded. The dashed vertical line marks the original training depth. The arrow at the dotted line shows the gain from late supervision at the forced depth *T*. Each dot shows how far a selected policy runs and how often it returns a correct answer for one training seed.

## Reproduce the results

The per-item evaluation traces are included. To score them on a CPU, run these commands from the repository root with Python 3.9 or later.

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

`python reproduce.py --full` recomputes and checks all five JSON records against `paper/results/`, then writes the table rows and figures to `output/`. It takes about two minutes. To redraw just Figure 1 and Figure S1 from the saved estimates, run `python reproduce.py --figures`.

## Contents

| Path | Contents |
| --- | --- |
| `reproduce.py`, `analysis/` | Scoring, bootstrap intervals, tables and figures |
| `data/` | Per-item evaluation traces for validation and held-out items, and the archive of the earlier validation study ([layout](data/README.md)) |
| `protocol/` | Held-out protocol, frozen policies and checkpoint hashes, fixed on 16 November 2026 before any held-out item was evaluated |
| `paper/` | Paper, supplement, Figure 1 and the result records that the script checks against |
| [examples/one_maze.ipynb](examples/one_maze.ipynb) | Follow one maze through 800 ticks, or open the notebook in Jupyter to try another |

## License and credits

The analysis code and the eight per-item trace files are released under the [Apache 2.0 license](LICENSE). The archive of the earlier study includes the upstream license for its CTM source snapshots.

The maze model starts from Sakana AI's [Continuous Thought Machines](https://github.com/SakanaAI/continuous-thought-machines) checkpoint. We trained the parity CTM on generated sequences and evaluated the public [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) and [Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B) models on [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc).

To cite the paper, use [`CITATION.cff`](CITATION.cff) or the "Cite this repository" button on GitHub.
