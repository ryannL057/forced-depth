"""Held-out accuracy at every depth and under each frozen policy, for Figure 1."""

from .accuracy import pick
from .data import ARMS, FROZEN


def figure_curves(held):
    out = {'status': 'post hoc export for Figure 1; held-out split', 'families': {}}
    for family, fz in FROZEN["families"].items():
        row = {'forced_depth': int(fz['forced_policy'].split('@')[1]), 'arms': {}}
        for arm in ARMS:
            correct = held[family]['arms'][arm]['correct']
            policy = pick(held[family]['arms'][arm]['policies'], fz['arms'][arm]['policy_index'])
            row['arms'][arm] = {
                'accuracy_by_depth_per_seed': [[round(float(v), 6) for v in seed] for seed in correct.mean(axis=1)],
                'policy': [{'name': name, 'executed_depth': int(name.split('@')[1]),
                            'accuracy': round(float(acc), 6)}
                           for name, acc in zip(fz['arms'][arm]['policy'], policy.mean(axis=1))],
            }
        out['families'][family] = row
    return out
