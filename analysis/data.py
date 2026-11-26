"""Read per-item trajectories and recover the outcome of each candidate policy."""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "paper" / "results"
FROZEN = json.loads((ROOT / "protocol" / "FROZEN_POLICIES.json").read_text())
FILES = {
    "CTM matched": "mazes.npz",
    "Parity": "parity.npz",
    "Ouro-1.4B": "ouro-1.4b.npz",
    "Ouro-2.6B": "ouro-2.6b.npz",
}
ARMS = ("base", "early", "late")
TRAINING_DEPTH = {"CTM matched": 75, "Parity": 75, "Ouro-1.4B": 4, "Ouro-2.6B": 4}


def load(split):
    """Return the per-seed, per-item outcomes, in the original item order."""
    if split not in ("validation", "heldout"):
        raise ValueError(f"Unknown split: {split}")
    data = {}
    for family, filename in FILES.items():
        spec = FROZEN["families"][family]
        with np.load(ROOT / "data" / split / filename, allow_pickle=False) as archive:
            names = archive["policy_names"].tolist()
            if names != spec["policy_order"]:
                raise ValueError(f"{family}: unexpected policy order")
            budgets = np.array([int(name.split("@")[1]) for name in names])
            ids = archive["item_ids"]
            arms = {}
            for arm in ARMS:
                correct = archive[f"{arm}_correct"]
                read = archive[f"{arm}_read_depth"]
                n_seeds = len(spec["arms"][arm]["seeds"])
                if correct.shape != (n_seeds, len(ids), max(budgets)):
                    raise ValueError(f"{split}/{family}/{arm}: unexpected trajectory shape")
                if read.shape != (n_seeds, len(ids), len(names)) or np.any((read < 1) | (read > budgets)):
                    raise ValueError(f"{split}/{family}/{arm}: invalid policy read depth")
                arms[arm] = {
                    "correct": correct,
                    "covered": correct.any(axis=2),
                    "policies": np.take_along_axis(correct, read - 1, axis=2),
                }
                if "num_choices" in archive:
                    arms[arm]["predictions"] = archive[f"{arm}_predictions"]
            data[family] = {"arms": arms, "item_ids": ids}
            if "num_choices" in archive:
                data[family]["num_choices"] = archive["num_choices"]
    return data


def check_selection(validation):
    """Recover every frozen policy by maximizing validation accuracy within a seed."""
    for family, spec in FROZEN["families"].items():
        for arm in ARMS:
            scores = validation[family]["arms"][arm]["policies"].mean(axis=1)
            # The first maximum prefers the shallower depth, then the earlier rule.
            winners = scores.argmax(axis=1)
            if winners.tolist() != spec["arms"][arm]["policy_index"]:
                raise ValueError(f"{family}/{arm}: validation selection differs from the protocol")
