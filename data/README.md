# Evaluation traces

Each file holds one comparison on one split. The validation examples determine a policy for each model and training seed. The same policy then scores fresh held-out examples. The two Ouro sizes share the same ARC-Easy items.

| File | Validation items | Held-out items | Paired training seeds | Forced depth | Deepest run |
| --- | ---: | ---: | --- | ---: | ---: |
| `mazes.npz` | 1,000 | 3,000 | 42, 1042, 2042 | 400 ticks | 800 ticks |
| `parity.npz` | 2,000 | 2,000 | 0, 1, 2 | 150 ticks | 800 ticks |
| `ouro-1.4b.npz`, `ouro-2.6b.npz` | 512 | 520 | 20260821, 20260822, 20260823 | 32 loops | 32 loops |

## One maze

Maze 1000 is the first item in the held-out file. With training seed 42, the early-supervised model first finds its route at tick 65. From the repository root, you can inspect the same route at two later ticks.

```python
import numpy as np

with np.load("data/heldout/mazes.npz") as run:
    item = np.flatnonzero(run["item_ids"] == 1000).item()
    correct = run["early_correct"][0, item]

print(correct[[74, 399]].tolist())  # [True, False] at ticks 75 and 400
```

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

The November 16 freeze manifest identifies the original evaluation programs by hash. Its three entries for the protocol, policy choices and checkpoint list are also in `protocol/SHA256SUMS` for local verification. The result files keep the names cited in Section S10. [Frozen policies](../protocol/FROZEN_POLICIES.json) · [Freeze manifest](../protocol/FREEZE.sha256) · [Result files](../paper/results)

## Earlier experiments

Sections S1 through S9 describe the earlier validation study, which used one parity training seed. Its archive includes per-item arrays, training-code snapshots, protocol records and their source inventory. To reproduce its principal numbers from the repository root, run

```bash
python -m zipfile -e data/validation-evidence.zip output/validation
python output/validation/evidence/reproduce_key_results.py --output output/validation-summary.json
```

The analysis code and the eight per-item trace files use the [Apache 2.0 license](../LICENSE). The earlier archive includes the upstream license for its CTM source snapshots.

The maze model starts from Sakana AI's CTM checkpoint. We trained the parity CTM on generated sequences and evaluated the two public Ouro models on ARC-Easy. [Continuous Thought Machines](https://github.com/SakanaAI/continuous-thought-machines) · [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) · [Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B) · [ARC](https://huggingface.co/datasets/allenai/ai2_arc)
