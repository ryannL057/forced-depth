# Forced-Depth Accuracy Can Reverse the Verdict on Training Changes in Looped Models

Ruian Lei and Zenglin Xu · ICAART 2027

[Paper (PDF)](paper/paper.pdf) · [Supplement (PDF)](paper/supplement.pdf) · [Walk through one maze](examples/one_maze.ipynb)

We fine-tuned the same Continuous Thought Machine (CTM) maze solver twice, applying the training loss at different ticks. Both models give the right route at tick 75 on the first held-out maze. At tick 400 only the late-supervised model still has it.

[![Correctness at every tick for maze 1000. Both models are correct at tick 75. At tick 400 only the late-supervised model is correct.](examples/one_maze.png)](examples/one_maze.ipynb)

*Dark bands mark the ticks at which the whole route is correct. Open the notebook in Jupyter to try another maze or training seed.*

Across 3,000 mazes, scoring tick 400 favors late supervision. When each model uses a rule chosen on validation mazes to decide which route to return, the early-supervised model solves more. We also tested a CTM on parity and two Ouro language models on ARC-Easy. [Figure 1](paper/figure-1.png)

## Reproduce the comparison

With Python 3.9 or later, run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

The script selects a rule for each model and training seed on validation data, then scores the held-out items on a CPU. Two rows from the output are shown here in percentage points, with paired 95% bootstrap intervals.

| Training change | Forced depth | Selected policy |
| --- | ---: | ---: |
| Mazes, late vs early | +75.6 [+73.1, +78.2] | −1.4 [−2.2, −0.6] |
| Ouro-1.4B, early vs unmodified | −11.1 [−16.2, −6.0] | +9.6 [+6.5, +12.8] |

To redraw Figure 1 and Figure S1 from the saved estimates, run `python reproduce.py --figures`. To recompute the estimates, tables and figures from the per-item traces, run `python reproduce.py --full`. Results go into `output/`.

[Data and validation diagnostic](data/README.md#before-training-another-model) · [Held-out protocol](protocol/PROTOCOL_FROZEN_HELDOUT_20261116.md) · [Citation](CITATION.cff) · [License](LICENSE)
