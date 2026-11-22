"""Exploratory contrasts, the coverage/retention split and the policy gain bound."""

import numpy as np

from .accuracy import outcomes
from .data import ARMS, FROZEN


REPLICATES = 200_000
BATCH = 2_000
RNG_SEED = 20261117
CONTRASTS = [('early', 'base'), ('late', 'base'), ('late', 'early')]
MEASURES = ['forced', 'policy']
N_TABLE_INTERVALS = 24          # 4 comparisons x 3 contrasts x 2 measures
N_PREDICTION_INTERVALS = 8      # P1: 4, P2: 2, P4: 2 (P3 is a non-superiority statement)


def bootstrap(d, n_seed, n_item, rng):
    """Draws of the six contrasts, columns ordered as CONTRASTS x MEASURES."""
    draws = np.empty((REPLICATES, len(CONTRASTS) * len(MEASURES)))
    stack = {k: v.T.copy() for k, v in d.items()}          # items x seeds
    for start in range(0, REPLICATES, BATCH):
        w = rng.multinomial(n_item, np.full(n_item, 1 / n_item), size=BATCH) / n_item
        seeds = rng.integers(0, n_seed, (BATCH, n_seed))
        rows = np.arange(BATCH)[:, None]
        mean = {}
        for k, x in stack.items():
            per_seed = w @ x                                 # batch x seeds
            mean[k] = per_seed[:, 0] if x.shape[1] == 1 else per_seed[rows, seeds].mean(axis=1)
        col = 0
        for a, b in CONTRASTS:
            for m in MEASURES:
                draws[start:start + BATCH, col] = mean[f'{a}_{m}'] - mean[f'{b}_{m}']
                col += 1
    return draws


def bootstrap_unreturned(policy, covered, n_seed, n_item, rng):
    """Draws of late-minus-early G, where G = coverage over the deepest run minus policy accuracy.

    Same crossed item-and-seed resample as `bootstrap`, seeds paired between the two models.
    """
    gap = {arm: (covered[arm] - policy[arm]).T.copy() for arm in ('early', 'late')}   # items x seeds
    draws = np.empty(REPLICATES)
    for start in range(0, REPLICATES, BATCH):
        w = rng.multinomial(n_item, np.full(n_item, 1 / n_item), size=BATCH) / n_item
        seeds = rng.integers(0, n_seed, (BATCH, n_seed))
        rows = np.arange(BATCH)[:, None]
        mean = {arm: (w @ x)[rows, seeds].mean(axis=1) for arm, x in gap.items()}
        draws[start:start + BATCH] = mean['late'] - mean['early']
    return draws


def interval(x, alpha):
    lo, hi = np.percentile(x, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return [round(float(lo), 6), round(float(hi), 6)]


def summarise(held, stored, dry, exact):
    """Return the paper's exploratory estimates and unrounded inputs to Table 2."""
    out = {'status': 'post hoc; not part of the frozen protocol',
           'replicates': REPLICATES, 'rng_seed': RNG_SEED, 'families': {}}
    unrounded = {}
    for family, spec in FROZEN["families"].items():
        arms = held[family]["arms"]
        values = outcomes(arms, spec)
        d = {f"{arm}_{measure}": values[arm, measure].astype(float)
             for arm in ARMS for measure in MEASURES}
        n_seed, n_item = d["early_policy"].shape
        T = int(spec["forced_policy"].split("@")[1])
        unrounded[family] = {"d": d, "T": T, "n": n_item,
                             "policies": {a: spec["arms"][a]["policy"] for a in ARMS}}

        # Multiplicity-adjusted intervals over the twelve contrasts.
        rng = np.random.default_rng(RNG_SEED)
        draws = bootstrap(d, n_seed, n_item, rng)
        row = {'n_items': n_item, 'contrasts': {}}
        col = 0
        for a, b in CONTRASTS:
            for m in MEASURES:
                est = d[f'{a}_{m}'].mean() - d[f'{b}_{m}'].mean()
                x = draws[:, col]
                frozen_ci = stored['families'][family]['contrasts'][f'{m}_{a}_minus_{b}']
                assert abs(frozen_ci['estimate'] - est) < 1e-4
                row['contrasts'][f'{m}_{a}_minus_{b}'] = {
                    'estimate': round(float(est), 6),
                    'ci95_frozen_run': [round(exact[family][f'{m}_{a}_minus_{b}'][1], 6),
                                        round(exact[family][f'{m}_{a}_minus_{b}'][2], 6)],
                    'ci95_frozen_run_as_stored': frozen_ci['ci95'],
                    'ci95_this_run': interval(x, .05),
                    'bonferroni24': interval(x, .05 / N_TABLE_INTERVALS),
                    'bonferroni8': interval(x, .05 / N_PREDICTION_INTERVALS),
                    'validation_estimate': dry['families'][family]['contrasts'][f'{m}_{a}_minus_{b}']['estimate'],
                    'validation_ci95': dry['families'][family]['contrasts'][f'{m}_{a}_minus_{b}']['ci95'],
                }
                col += 1

        # Split forced accuracy into coverage and retention within each seed.
        cov, term, ret, cov_max = {}, {}, {}, {}
        for arm in ('base', 'early', 'late'):
            c = arms[arm]['correct']
            assert c.shape[1] == n_item
            cov[arm] = c[:, :, :T].any(axis=2).mean(axis=1)
            term[arm] = c[:, :, T - 1].mean(axis=1)
            ret[arm] = term[arm] / cov[arm]
            cov_max[arm] = c.any(axis=2).mean(axis=1)
            assert np.allclose(term[arm], d[f'{arm}_forced'].mean(axis=1))
            assert np.allclose(cov_max[arm], arms[arm]['covered'].mean(axis=1))
        cov_term = float(((cov['late'] - cov['early']) * (ret['late'] + ret['early']) / 2).mean())
        ret_term = float(((ret['late'] - ret['early']) * (cov['late'] + cov['early']) / 2).mean())
        forced_diff = float(term['late'].mean() - term['early'].mean())
        assert abs(cov_term + ret_term - forced_diff) < 1e-9
        pol = {a: float(d[f'{a}_policy'].mean()) for a in ('base', 'early', 'late')}
        row['split_at_forced_depth'] = {
            'T': T,
            'coverage_at_T': {a: round(float(cov[a].mean()), 6) for a in cov},
            'retention_at_T': {a: round(float(ret[a].mean()), 6) for a in ret},
            'forced_difference': round(forced_diff, 6),
            'coverage_term': round(cov_term, 6),
            'retention_term': round(ret_term, 6),
            'coverage_difference_at_T': round(float((cov['late'] - cov['early']).mean()), 6),
            'coverage_difference_at_T_per_seed': [round(float(v), 6) for v in cov['late'] - cov['early']],
        }

        # Coverage at the deepest run bounds any policy in the family.
        U = float(cov_max['early'].mean()) - pol['early']
        dC = float(cov_max['late'].mean() - cov_max['early'].mean())
        row['ceiling'] = {
            'coverage_deepest': {a: round(float(cov_max[a].mean()), 6) for a in cov_max},
            'coverage_difference_deepest': round(dC, 6),
            'coverage_difference_deepest_per_seed': [round(float(v), 6) for v in cov_max['late'] - cov_max['early']],
            'coverage_difference_deepest_ci95': [round(exact[family]['coverage_late_minus_early'][1], 6),
                                                 round(exact[family]['coverage_late_minus_early'][2], 6)],
            'U_early': round(U, 6),
            'upper_bound': round(dC + U, 6),
            'policy_difference': round(pol['late'] - pol['early'], 6),
            'u_early_policy_minus_forced': round(pol['early'] - float(term['early'].mean()), 6),
        }
        # The policy difference is the coverage change minus the change in unreturned coverage.
        covered = {a: arms[a]['covered'].astype(float) for a in ('early', 'late')}
        policy = {a: d[f'{a}_policy'] for a in ('early', 'late')}
        G = {a: float((covered[a] - policy[a]).mean()) for a in ('early', 'late')}
        dG = G['late'] - G['early']
        assert abs((pol['late'] - pol['early']) - (dC - dG)) < 1e-9
        dG_draws = bootstrap_unreturned(policy, covered, n_seed, n_item, np.random.default_rng(RNG_SEED + 1))
        row['unreturned_coverage'] = {
            'G': {a: round(G[a], 6) for a in G},
            'difference_late_minus_early': round(dG, 6),
            'per_seed': [round(float(v), 6) for v in
                         (covered['late'] - policy['late']).mean(axis=1) - (covered['early'] - policy['early']).mean(axis=1)],
            'ci95': interval(dG_draws, .05),
            'policy_difference_equals_dC_minus_dG': True,
        }
        unrounded[family].update(cov_term=cov_term, ret_term=ret_term,
                                 found={a: float(cov_max[a].mean()) for a in cov_max})
        row['accuracy'] = {a: {'policy': round(pol[a], 6),
                               'forced': round(float(term[a].mean()), 6),
                               'policy_per_seed': [round(float(v), 6) for v in d[f'{a}_policy'].mean(axis=1)],
                               'forced_per_seed': [round(float(v), 6) for v in term[a]]}
                           for a in ('base', 'early', 'late')}

        out['families'][family] = row

    def reversal(c, a, b, key):
        f, p = c[f'forced_{a}_minus_{b}'], c[f'policy_{a}_minus_{b}']
        if f['estimate'] * p['estimate'] >= 0:
            return 'same sign'
        excl = lambda i: i[0] > 0 or i[1] < 0
        return 'supported' if excl(f[key]) and excl(p[key]) else 'point estimate only'
    out['reversals'] = {
        key: {f'{fam}: {a}-{b}': reversal(row['contrasts'], a, b, key)
              for fam, row in out['families'].items() for a, b in CONTRASTS}
        for key in ('ci95_frozen_run', 'bonferroni24')}
    return out, unrounded
