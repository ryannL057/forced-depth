# Held-out confirmation of the policy comparison — FROZEN before any held-out item is evaluated (2026-11-16)

**STATUS: FROZEN 2026-11-16 on the author's instruction "留出集跑一下，seed1,2都进去",
treated as the freeze decision as in the earlier protocols. Record: `FREEZE.sha256`.**

This file is also the separate frozen amendment that
`analysis/gate0_20260729/REVISED_GATE0_BRIDGE_PLAN_FROZEN_20260729.md` and
`analysis/gate0_20260802_confirmatory/GATE0_CONFIRMATORY_PROTOCOL_FROZEN_20260802.md`
require before the maze `reserve` split is opened.

## Why

*(Public copy: the opening paragraph of this section was reworded after the
freeze. The rest of the file is as frozen.)*

Repeated split-half evaluation on previously inspected data cannot give
independent confirmation of the policy-selection results. This run therefore
uses a separate validation set and an untouched test set, and adds training
seeds for parity, which relied on a single run in the submitted paper.

The inspected split now serves as the validation set: each model's policy is
chosen there and then fixed. The held-out items below are the test set and are
scored once.

## What is fixed before the run

**Models.** The 26 checkpoints in `CHECKPOINTS.sha256`. For the CTM and both
Ouro comparisons these are the checkpoints behind Table 3 of the submitted
paper; each hash was checked against the training manifest or the stored
evaluation record. Parity uses three training seeds. Seeds 1 and 2 were trained
and evaluated on 2026-09-06/07 under
`analysis/eight_point_20260830/PROTOCOL_AMENDMENT_TIER2_PARITY_SEEDS_20260905.md`
and were not used in the submitted paper, which reports seed 0 only.

**Policies.** `FROZEN_POLICIES.json`, written by `freeze_policies.py` from the
inspected split alone: for each model and training seed, the full-sample winner
in the paper's policy family (Table 1 of the paper), ties broken by shallower
executed depth and then rule order. For the CTM, Ouro and parity seed 0 these
are the winners already printed in Table 3.

| comparison | unmodified | early, by seed | late, by seed |
|---|---|---|---|
| CTM matched | H75 | F75, H75, H75 | H75, H75, F75 |
| Parity | H75 | H75, H75, H75 | F150, F150, F150 |
| Ouro-1.4B | G8 | F4, F4, F4 | F8, F4, F4 |
| Ouro-2.6B | G8 | F4, F4, G8 | G8, G8, F8 |

The parity seed-1 and seed-2 policies were selected today on the inspected
parity item set (generator seed 20260805). On that set the seed-1
late-supervised model reaches only .580 at T=150, against .964 and .965 for
seeds 0 and 2.

**Instruments.** The three evaluation programs are run unchanged:
`analysis/gate0_20260729/gate0_posthoc.py` (mazes),
`analysis/parity_second_task/parity_horizon_eval.py` through
`parity_heldout_eval.py` (which changes only the item-generator seed and the
output location), and `analysis/ouro_retention/ouro_repair_eval.py` through
`ouro_heldout_eval.py` (which only adds a named slice), with
`ouro_retention_audit.py` for the unmodified checkpoints. Before freezing, each
instrument was re-run on already-inspected items and compared with its stored
output: 64 confirmation mazes at four depths, 2000 parity sequences at five
horizons, and 16 ARC-Easy items for each Ouro size. All four reproduced the
stored correctness, selected ticks, scores and margins exactly.

**Analysis.** `heldout_analysis.py`, using the loaders in `heldout_lib.py`. The
loaders rebuild the published policy arrays from the raw caches exactly
(asserted against `paper_icaart/evidence/arrays`). Run on the inspected split,
the analysis returns the submitted paper's numbers (`DRYRUN_INSPECTED.json`).

## Held-out data

| comparison | items | status |
|---|---|---|
| CTM matched | `reserve` split of `analysis/gate0_20260729/eval_manifest.json`, n=3000 | never evaluated; this is its single post-freeze use |
| Parity | 2000 sequences from generator seed 20261116 | new; shares no sequence with the inspected set |
| Ouro-1.4B, Ouro-2.6B | ARC-Easy test, valid indices `[1856,2376)`, n=520, item digest `bb058d02…918a70f` | the "final untouched audit" slice of `analysis/eight_point_20260830/PROTOCOL_FROZEN_20260830.md`; never evaluated |

ARC-Easy `[1088,1600)` and `[1600,1856)` were used by other experiments
(visit routing, Track B, Track C) and are not used here.

All seven maze models are evaluated in one call at depths 75, 200, 400 and
800, and every per-item trajectory is stored, so the reserve does not need to
be opened again for a secondary question.

## Estimands and intervals

Primary, for each of the four comparisons: late minus early accuracy on the
held-out items when each model and seed returns its frozen policy's output,
averaged over training seeds.

Also reported: late minus early at the forced depth (T=400, 150, 32, 32); each
fine-tuned model minus the unmodified checkpoint under both measures; and late
minus early coverage over the deepest evaluated run.

Intervals are 95% percentile intervals from 10,000 crossed bootstrap
replicates over items and training seeds (generator seed 20261116, reset for
each comparison; seeds paired across the two models; the unmodified checkpoint
resampled over items only). Policies stay fixed inside every replicate.

## Predictions

These restate what the submitted paper says about the inspected split. No new
threshold is introduced.

- **P1.** In all four comparisons the forced-depth difference (late minus
  early) is positive and its interval excludes zero.
- **P2.** For the CTM and for parity, the interval of the policy difference
  lies wholly below zero.
- **P3.** For neither Ouro comparison does the interval of the policy
  difference lie wholly above zero.
- **P4.** For Ouro-1.4B, early minus unmodified is negative at the forced
  depth and positive under the frozen policies, with both intervals excluding
  zero.

## Reporting rule

Every estimate and interval above is reported, whatever its sign. No
comparison, seed or item is dropped or reweighted. Parity is reported per seed
as well as on average, because seed 1 differs from the other two. If a
prediction fails, the camera-ready says so and the sentence it supports is
revised. The accuracy a model would reach if its policy were re-selected on
the held-out items is computed for description only and is labelled as such.

## What this does not cover

No model is retrained and no training seed is added beyond the two parity
seeds that already exist. With three seeds per comparison, the intervals still
reflect item sampling more than training-run variation. The held-out items
come from the same distributions as the inspected ones, so this confirms the
policy comparison on new items and says nothing about tasks that need longer
computation.

## Deviations

None at freeze. Any deviation during execution is appended here with its date.
