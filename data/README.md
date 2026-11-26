# Evaluation traces

Each file holds one comparison on one split. The validation items determine a policy for each model and training seed, and that policy then scores fresh held-out items. The two Ouro sizes share the same ARC-Easy items.

| File | Validation items | Held-out items | Paired training seeds | Forced depth | Deepest run |
| --- | ---: | ---: | --- | ---: | ---: |
| `mazes.npz` | 1,000 | 3,000 | 42, 1042, 2042 | 400 ticks | 800 ticks |
| `parity.npz` | 2,000 | 2,000 | 0, 1, 2 | 150 ticks | 800 ticks |
| `ouro-1.4b.npz`, `ouro-2.6b.npz` | 512 | 520 | 20260821, 20260822, 20260823 | 32 loops | 32 loops |

To check the files against their recorded hashes, run this from the repository root. On macOS, use `shasum -a 256` in place of `sha256sum`.

```bash
(cd data && sha256sum -c SHA256SUMS)
(cd protocol && sha256sum -c SHA256SUMS)
```

## Array layout

The prefixes `base`, `early` and `late` denote the unmodified checkpoint and the two placements of the training loss. The base has one seed row. Early and late each have three, in the order given above.

| Array | Contents |
| --- | --- |
| `item_ids` | Maze manifest indices, parity sequence positions within the split, or ARC-Easy item IDs. |
| `policy_names` | Candidate policies in tie-breaking order. The suffix of each name is its executed depth. |
| `{arm}_correct` | Boolean array of shape (seeds, items, depths). Index 0 is the first tick or loop. |
| `{arm}_read_depth` | One-based depth of the output each candidate returns, of shape (seeds, items, policies). |
| `{arm}_predictions`, `num_choices` | For Ouro, the predicted option at every loop (zero-based) and the number of options per item. Section S10 uses these for its random-walk comparison. |

`terminal` returns the output at its stopping depth. The other rules return the best output seen up to the stopping depth, ranked by CTM certainty (`history`), the Ouro halting gate (`gate`) or the margin between the two highest option scores (`margin`). The maze evaluations recorded the selected tick directly. For parity and Ouro we took the first maximum of the saved scores up to each candidate depth. For example, `gate@8` runs eight loops even when it returns loop 3.

To recover a policy's correctness, index the trajectory at its read depth minus one. An item counts toward coverage at depth *T* if any of its first *T* correctness entries is true.

The [maze notebook](../examples/one_maze.ipynb) reads these arrays for one held-out item and plots the ticks at which each model gives the correct route ([sample plot](../examples/one_maze.png)).

## Before training another model

How much accuracy could a different output policy recover? Section 3.6 of the paper uses two gaps to answer that question. This example measures both for the unmodified CTM on 1,000 validation mazes. Run it from the repository root.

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

For another model, supply a correctness array with one row per validation item and one column per depth. Set `read_tick` to the one-based depth of the answer the policy returns for each item, and `depth` to the fixed depth you want to score.

## Protocol records

The hash check above verifies the protocol, the policy choices and the checkpoint list against `protocol/SHA256SUMS`. The November 16 freeze manifest also contains the hash of the validation dry run included in `paper/results/`. Its remaining six entries identify scripts in the original study repository. [Freeze manifest](../protocol/FREEZE.sha256) · [Validation dry run](../paper/results/DRYRUN_INSPECTED.json)

The protocol file is kept exactly as frozen, so its paths also point into that working repository. Its status line quotes the author's freeze instruction in Chinese, which reads "run the held-out set, and include seeds 1 and 2". `protocol/FROZEN_POLICIES.json` lists the policy chosen for each model and seed, and the result files in `paper/results/` keep the names cited in Section S10.

## Earlier experiments

Sections S1 through S9 of the supplement describe the earlier validation study, which used one parity training seed. Its archive includes per-item arrays, training-code snapshots, protocol records and their source inventory. To reproduce its principal numbers, run from the repository root

```bash
python -m zipfile -e data/validation-evidence.zip output/validation
python output/validation/evidence/reproduce_key_results.py --output output/validation-summary.json
```

The script also prints the whole summary as JSON. The `warning` near the end, under `mechanism_audit`, is expected: the legacy routing audit failed its implementation check, so the archive reports it only descriptively. The archive's own README was written for the submitted paper. Its section, table and figure numbers for the main paper differ from the camera-ready copy, and the supplement it calls `../supplement.pdf` is `paper/supplement.pdf` here.
