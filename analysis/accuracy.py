"""Accuracy contrasts under the November 16 held-out protocol."""

import numpy as np

from .data import ARMS, FROZEN


SEED = 20261116
REPLICATES = 10_000
CONTRASTS = (
    ("policy", "late", "early"),
    ("forced", "late", "early"),
    ("policy", "early", "base"),
    ("forced", "early", "base"),
    ("policy", "late", "base"),
    ("forced", "late", "base"),
    ("coverage", "late", "early"),
)


def pick(policies, columns):
    """Take the frozen policy column for each seed. The result is seeds × items."""
    return np.stack([policies[s, :, j] for s, j in enumerate(columns)])


def outcomes(arms, spec):
    fixed = spec["policy_order"].index(spec["forced_policy"])
    values = {}
    for arm in ARMS:
        policies = arms[arm]["policies"]
        values[arm, "policy"] = pick(policies, spec["arms"][arm]["policy_index"])
        values[arm, "forced"] = policies[:, :, fixed]
        values[arm, "coverage"] = arms[arm]["covered"]
    return values


def differences(means):
    return np.array([means[a, measure] - means[b, measure] for measure, a, b in CONTRASTS])


def bootstrap(values):
    """Resample shared items and paired training seeds with the frozen RNG sequence."""
    n_seed, n_item = values["early", "policy"].shape
    rng = np.random.default_rng(SEED)
    draws = np.empty((REPLICATES, len(CONTRASTS)))
    for draw in range(REPLICATES):
        seeds = rng.integers(0, n_seed, n_seed)
        items = rng.integers(0, n_item, n_item)
        paired = np.ix_(seeds, items)
        means = {}
        for (arm, measure), x in values.items():
            sample = x[:, items] if arm == "base" else x[paired]
            means[arm, measure] = sample.mean()
        draws[draw] = differences(means)
    estimates = differences({key: x.mean() for key, x in values.items()})
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return {
        f"{measure}_{a}_minus_{b}": (float(mean), float(lo), float(hi))
        for (measure, a, b), mean, lo, hi in zip(CONTRASTS, estimates, low, high)
    }


def rounded(values):
    return [round(float(v), 4) for v in values]


def score(data, source):
    result = {
        "source": source,
        "replicates": REPLICATES,
        "rng_seed": SEED,
        "policies": "frozen on the inspected split; none selected on the scored split",
        "interval": "95% percentile, crossed bootstrap over items and training seeds",
        "families": {},
    }
    exact = {}
    for family, spec in FROZEN["families"].items():
        arms = data[family]["arms"]
        values = outcomes(arms, spec)
        exact[family] = bootstrap(values)
        names = spec["policy_order"]
        row = {
            "n_items": len(data[family]["item_ids"]),
            "training_seeds": spec["arms"]["early"]["seeds"],
            "forced_depth": int(spec["forced_policy"].split("@")[1]),
            "frozen_policy": {arm: spec["arms"][arm]["policy"] for arm in ARMS},
            "accuracy": {},
            "contrasts": {},
        }
        for arm in ARMS:
            policy = values[arm, "policy"]
            forced = values[arm, "forced"]
            by_policy = arms[arm]["policies"].mean(axis=1)
            row["accuracy"][arm] = {
                "frozen_policy_per_seed": rounded(policy.mean(axis=1)),
                "frozen_policy": round(float(policy.mean()), 4),
                "forced_per_seed": rounded(forced.mean(axis=1)),
                "forced": round(float(forced.mean()), 4),
                "coverage": round(float(values[arm, "coverage"].mean()), 4),
                "best_reselected_on_this_split": round(float(by_policy.max(axis=1).mean()), 4),
                "winner_on_this_split": [names[j] for j in by_policy.argmax(axis=1)],
            }
        for key, (mean, lo, hi) in exact[family].items():
            row["contrasts"][key] = {"estimate": round(mean, 4), "ci95": rounded((lo, hi))}
        for measure in ("policy", "forced"):
            by_seed = values["late", measure].mean(axis=1) - values["early", measure].mean(axis=1)
            row["contrasts"][f"{measure}_late_minus_early"]["per_seed"] = rounded(by_seed)
        result["families"][family] = row

    def ci(family, contrast):
        return result["families"][family]["contrasts"][contrast]["ci95"]

    result["predictions"] = {
        "P1_forced_gain_positive": {
            f: ci(f, "forced_late_minus_early")[0] > 0 for f in data
        },
        "P2_policy_interval_below_zero": {
            f: ci(f, "policy_late_minus_early")[1] < 0 for f in ("CTM matched", "Parity")
        },
        "P3_policy_interval_not_above_zero": {
            f: ci(f, "policy_late_minus_early")[0] <= 0 for f in ("Ouro-1.4B", "Ouro-2.6B")
        },
        "P4_ouro14_early_reversal": (
            ci("Ouro-1.4B", "forced_early_minus_base")[1] < 0
            and ci("Ouro-1.4B", "policy_early_minus_base")[0] > 0
        ),
    }
    return result, exact
