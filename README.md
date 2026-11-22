# Forced-Depth Accuracy Can Reverse the Verdict on Training Changes in Looped Models

Ruian Lei and Zenglin Xu · ICAART 2027

[Paper (PDF)](paper/paper.pdf) · [Supplement (PDF)](paper/supplement.pdf) · [Held-out protocol](protocol/PROTOCOL_FROZEN_HELDOUT_20261116.md)

On the first held-out maze, an early-supervised Continuous Thought Machine gives the right route at tick 75 and a wrong one at tick 400. Across all 3,000 mazes, moving the training loss to later ticks raises accuracy at tick 400 by 75.6 percentage points. When each model can return an earlier route using a rule chosen on validation mazes, the late-supervised model trails the early one by 1.4 points.

![Held-out accuracy by depth for mazes, parity and both Ouro models. The dots mark the stopping depths and accuracies of the policies chosen on validation items.](paper/figure-1.png)

Ouro-1.4B gives a reversal in the other direction. Compared with the unmodified checkpoint, early-supervised fine-tuning loses 11.1 points at loop 32 and gains 9.6 points under the selected policies.

## Reproduce the comparison

Use Python 3.9 or later to score the saved model outputs on a CPU. From the repository root, run

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

The script recovers each model's policy from the validation items. It prints held-out accuracy differences with 95% intervals from 10,000 bootstrap draws over items and paired training seeds.

`python reproduce.py --full` also rebuilds the coverage and retention analyses, the numerical table rows in the paper and Section S10, Figure 1 and Figure S1. Results go into `output/`.

[Data and worked example](data/README.md) · [Citation](CITATION.cff) · [License (Apache 2.0)](LICENSE)
