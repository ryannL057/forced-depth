# Forced-Depth Accuracy Can Reverse the Verdict on Training Changes in Looped Models

Ruian Lei and Zenglin Xu · ICAART 2027

[Paper](paper/paper.pdf) · [Supplement](paper/supplement.pdf) · [Data](data/README.md) · [Evaluation protocol](protocol/PROTOCOL_FROZEN_HELDOUT_20261116.md)

Moving the training loss to later ticks helped a Continuous Thought Machine keep correct routes for longer. On 3,000 held-out mazes, this raised accuracy at tick 400 by 75.6 percentage points. When each model could return an earlier route using a rule chosen on validation mazes, the same training change lowered accuracy by 1.4 points.

## Reproduce the results

Run from the repository root with Python 3.9 or later.

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

The script runs on a CPU and prints accuracy differences with 95% bootstrap intervals for the maze and parity CTMs and the two Ouro models on ARC-Easy. Run `python reproduce.py --full` to rebuild the tables and figures in `output/`.
