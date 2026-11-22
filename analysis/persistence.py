"""Persistence of correct answers and the random-switching reference for Ouro."""

import numpy as np

from .data import ARMS, FROZEN


TRAINING_DEPTH = {'CTM matched': 75, 'Parity': 75, 'Ouro-1.4B': 4, 'Ouro-2.6B': 4}
RUN_LENGTHS = (1, 2, 3, 5, 10, 20)
REPLICATES, BATCH, RNG_SEED = 20_000, 2_000, 20261120


def crossed(a, b=None, rng=None):
    """Interval for mean(a) - mean(b) (or mean(a)), a and b: seeds x items, seeds paired."""
    n_seed, n_item = a.shape
    a = a.astype(float)
    x = (a if b is None else a - b.astype(float)).T            # items x seeds
    draws = np.empty(REPLICATES)
    for start in range(0, REPLICATES, BATCH):
        w = rng.multinomial(n_item, np.full(n_item, 1 / n_item), size=BATCH) / n_item
        seeds = rng.integers(0, n_seed, (BATCH, n_seed))
        draws[start:start + BATCH] = (w @ x)[np.arange(BATCH)[:, None], seeds].mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def r(x):
    return round(float(x), 6)


def walk_accuracy(start_correct, steps, choices):
    """P(at the gold option after `steps` uniformly random moves to another option)."""
    p = start_correct.astype(float)
    remaining = steps.astype(int).copy()
    while (remaining > 0).any():
        move = remaining > 0
        p = np.where(move, (1 - p) / (choices - 1), p)
        remaining = remaining - move
    return p


def longest_run(c):
    current = np.zeros(c.shape[:-1], dtype=int)
    best = current.copy()
    for t in range(c.shape[-1]):
        current = (current + 1) * c[..., t]
        best = np.maximum(best, current)
    return best


def switch_reference(predictions, correct, choices, cut):
    """Preserve prefix and switch locations; marginalize random suffix labels.

    Conditional on not yet hitting gold, each switch misses it with
    probability (m-2)/(m-1). The formula also covers two-choice items and
    zero switches (0**0=1). Prefix correctness is retained, not randomized.
    """
    if not 1 <= cut <= predictions.shape[-1]:
        raise ValueError('cut outside trajectory')
    if np.any(choices < 2):
        raise ValueError('at least two answer options required')
    sw = (predictions[..., cut:] != predictions[..., cut-1:-1]).sum(-1)
    prefix = correct[..., :cut].any(-1)
    q = 1.0 - ((choices - 2) / (choices - 1)) ** sw
    return np.where(prefix, 1.0, q), sw, prefix


def summarise(heldout):
    out = {'status': 'post hoc, exploratory; held-out split', 'replicates': REPLICATES,
           'rng_seed': RNG_SEED, 'families': {}}
    for family, spec in FROZEN["families"].items():
        rng = np.random.default_rng(RNG_SEED)
        t = TRAINING_DEPTH[family]
        arms = heldout[family]['arms']
        c = {a: arms[a]['correct'] for a in ARMS}
        by = {a: c[a][:, :, :t].any(axis=2) for a in c}                 # found by the training depth
        ever = {a: c[a].any(axis=2) for a in c}
        after = {a: ever[a] & ~by[a] for a in c}                        # found only after it
        row = {'training_depth': t, 'arms': {}, 'late_minus_early': {}}
        for a in c:
            row['arms'][a] = {'found_by_training_depth': r(by[a].mean()),
                              'found_only_after': r(after[a].mean()),
                              'found': r(ever[a].mean()),
                              'found_only_after_per_seed': [r(v) for v in after[a].mean(axis=1)]}
        for name, x in (('found_by_training_depth', by), ('found_only_after', after), ('found', ever)):
            row['late_minus_early'][name] = {
                'difference': r(x['late'].mean() - x['early'].mean()),
                'per_seed': [r(v) for v in x['late'].mean(axis=1) - x['early'].mean(axis=1)],
                'ci95': crossed(x['late'], x['early'], rng)}

        if family.startswith('Ouro'):
            choices = heldout[family]['num_choices']
            ref = {}
            for a in c:
                q_all, sw_all = [], []
                for k, predictions in enumerate(arms[a]['predictions']):
                    q, sw, prefix = switch_reference(predictions, c[a][k], choices, t)
                    assert np.array_equal(prefix, by[a][k])
                    q_all.append(np.where(prefix, 0.0, q))               # chance of a first hit after t
                    sw_all.append(sw)
                ref[a] = np.stack(q_all)
                row['arms'][a].update({
                    'reference_found_only_after': r(ref[a].mean()),
                    'reference_found_only_after_per_seed': [r(v) for v in ref[a].mean(axis=1)],
                    'answer_changes_after_training_depth_per_item': r(np.mean(sw_all)),
                    'observed_minus_reference': r(after[a].mean() - ref[a].mean()),
                    'observed_minus_reference_ci95': crossed(after[a].astype(float), ref[a], rng)})
            row['late_minus_early']['reference_found_only_after'] = {
                'difference': r(ref['late'].mean() - ref['early'].mean()),
                'per_seed': [r(v) for v in ref['late'].mean(axis=1) - ref['early'].mean(axis=1)]}

        T = int(spec['forced_policy'].split('@')[1])
        if family.startswith('Ouro'):
            row['walk'] = {}
            for a in c:
                obs, pred, steps = [], [], []
                for pr, co in zip(arms[a]['predictions'], c[a]):
                    n_steps = (pr[:, t:T] != pr[:, t - 1:T - 1]).sum(axis=1)
                    obs.append(co[:, T - 1].astype(float))
                    pred.append(walk_accuracy(co[:, t - 1], n_steps, choices))
                    steps.append(n_steps.mean())
                obs, pred = np.stack(obs), np.stack(pred)
                row['walk'][a] = {
                    'accuracy_at_training_depth': r(c[a][:, :, t - 1].mean()),
                    'answer_changes_per_item': r(np.mean(steps)),
                    'observed_forced_accuracy': r(obs.mean()),
                    'random_walk_prediction': r(pred.mean()),
                    'observed_minus_prediction': r(obs.mean() - pred.mean()),
                    'observed_minus_prediction_per_seed': [r(v) for v in obs.mean(axis=1) - pred.mean(axis=1)],
                    'observed_minus_prediction_ci95': crossed(obs, pred, rng)}
        else:
            row['departures'] = {}
            for a in c:
                start = c[a][:, :, t - 1]
                stayed = c[a][:, :, t - 1:T].all(axis=2)
                left = start & ~stayed
                back = left & c[a][:, :, T - 1]
                row['departures'][a] = {
                    'correct_at_training_depth': r(start.mean()),
                    'left_the_answer_by_T': r(left.mean()),
                    'never_left': r(stayed.mean()),
                    'forced_accuracy': r(c[a][:, :, T - 1].mean()),
                    'of_those_that_left_correct_again_at_T': r(back.sum() / max(left.sum(), 1))}

        runs = {a: longest_run(c[a]) for a in ('early', 'late')}
        row['persistence'] = {}
        for k in RUN_LENGTHS:
            e, l = runs['early'] >= k, runs['late'] >= k
            row['persistence'][str(k)] = {'early': r(e.mean()), 'late': r(l.mean()),
                                          'difference': r(l.mean() - e.mean()),
                                          'per_seed': [r(v) for v in l.mean(axis=1) - e.mean(axis=1)],
                                          'ci95': crossed(l, e, rng)}
        out['families'][family] = row
    return out
