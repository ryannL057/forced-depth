# Evaluation traces

Each file holds one comparison on one split. The validation examples determine a policy for each model and training seed. The same policy then scores fresh held-out examples. The two Ouro sizes share the same ARC-Easy items.

| File | Validation items | Held-out items | Paired training seeds | Forced depth | Deepest run |
| --- | ---: | ---: | --- | ---: | ---: |
| `mazes.npz` | 1,000 | 3,000 | 42, 1042, 2042 | 400 ticks | 800 ticks |
| `parity.npz` | 2,000 | 2,000 | 0, 1, 2 | 150 ticks | 800 ticks |
| `ouro-1.4b.npz`, `ouro-2.6b.npz` | 512 | 520 | 20260821, 20260822, 20260823 | 32 loops | 32 loops |

## Before training another model

How much accuracy could a different output rule recover? The diagnostic in Section 3.6 needs only the current model and validation items. This example uses the unmodified CTM on 1,000 validation mazes. Run it from the repository root.

```python
import numpy as np

with np.load("data/validation/mazes.npz") as run:
    correct = run["base_correct"][0]  # items × ticks, starting at tick 1
    column = run["policy_names"].tolist().index("history@75")
    read_tick = run["base_read_depth"][0, :, column]

at_400 = correct[:, 399].sum()
by_400 = correct[:, :400].any(axis=1).sum()
by_800 = correct.any(axis=1).sum()
returned = correct[np.arange(len(correct)), read_tick - 1].sum()
print(at_400, by_400, by_800, returned)  # 148 978 978 963
```

At tick 400 the model solves 148 mazes. By then it has already given the correct route for 978. The difference of 830 mazes (83.0 points) bounds what any rule stopping by tick 400 could gain over reading tick 400 itself. Across all 800 ticks the model still finds 978 solutions, and its validation-selected rule returns 963. A training change that leaves coverage unchanged can therefore add at most 15 solves (1.5 points) on these items.

## Array layout

The prefixes `base`, `early` and `late` denote the unmodified checkpoint and the two placements of the training loss. The base has one seed row. Early and late each have three, in the order above.

| Array | Contents |
| --- | --- |
| `item_ids` | Maze manifest indices, parity sequence positions within the split, or ARC-Easy item IDs. |
| `policy_names` | Candidate policies in tie-breaking order. The suffix of each name is its executed depth. |
| `{arm}_correct` | Boolean array of shape (seeds, items, depths). Index 0 is the first tick or loop. |
| `{arm}_read_depth` | One-based depth of the output each candidate returns, of shape (seeds, items, policies). |
| `{arm}_predictions`, `num_choices` | For Ouro, the predicted option at every loop (zero-based) and the number of options per item. Section S10 uses these for its random-walk comparison. |

`terminal` returns the last output. The other rules return the highest-scoring output seen by the stopping depth. They use CTM certainty (`history`), the Ouro halting gate (`gate`), or the margin between the two highest option scores (`margin`). The maze evaluations recorded the selected tick directly. For parity and Ouro we took the first maximum of the saved scores up to each candidate depth. For example, `gate@8` executes eight loops even when it returns loop 3.

To recover a policy's correctness, index the trajectory at its read depth minus one. Taking the maximum over the first *T* correctness entries gives the item's contribution to coverage at *T*.

The maze notebook reads these arrays for one held-out item and plots the ticks at which each model gives the correct route. [Notebook](../examples/one_maze.ipynb) · [Sample plot](../examples/one_maze.png)

The November 16 freeze manifest identifies the original evaluation programs by hash. Its three entries for the protocol, policy choices and checkpoint list are also in `protocol/SHA256SUMS` for local verification. The result files keep the names cited in Section S10. [Frozen policies](../protocol/FROZEN_POLICIES.json) · [Freeze manifest](../protocol/FREEZE.sha256) · [Result files](../paper/results)

## Earlier experiments

Sections S1 through S9 describe the earlier validation study, which used one parity training seed. Its archive includes per-item arrays, training-code snapshots, protocol records and their source inventory. To reproduce its principal numbers from the repository root, run

```bash
python -m zipfile -e data/validation-evidence.zip output/validation
python output/validation/evidence/reproduce_key_results.py --output output/validation-summary.json
```

The analysis code and the eight per-item trace files use the [Apache 2.0 license](../LICENSE). The earlier archive includes the upstream license for its CTM source snapshots.

The maze model starts from Sakana AI's CTM checkpoint. We trained the parity CTM on generated sequences and evaluated the two public Ouro models on ARC-Easy. [Continuous Thought Machines](https://github.com/SakanaAI/continuous-thought-machines) · [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) · [Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B) · [ARC](https://huggingface.co/datasets/allenai/ai2_arc)
