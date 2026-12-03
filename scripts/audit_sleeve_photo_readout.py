"""Test frozen photo readout against balanced donor-label permutations and held-out donor pairs."""

import argparse
import csv
from pathlib import Path

import numpy as np
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from scipy.stats import rankdata
from test_shared_sleeve_reach_families import save


def matrices(root, split, per, key):
    rows = []
    for h in ("plain", "gather"):
        for n in range(per):
            with np.load(root / f"{split}_{h}_{n:02d}.npz", allow_pickle=False) as f:
                rows.append(f[key])
    return np.stack(rows).astype(np.float64)


def run(a):
    inp = a.study / "scores32.csv"
    with inp.open(newline="") as f:
        scores = list(csv.DictReader(f))
    reg = read(a.study / "registration.json")
    if any(len(v) != 32 for v in reg["training"].values()) or any(
        len(v) != 41 for v in reg["test"].values()
    ):
        raise ValueError("Incomplete registered bank")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "seed": 2371,
            "shuffles": 9999,
            "source": digest(inp),
            "model": digest(a.study / "features_protocol.json"),
            "code": digest(Path(__file__)),
            "donor_validation": "withhold one donor from each class with equal within-class rank",
        },
    )
    labels = np.repeat([0, 1], 32)
    truth = np.repeat([0, 1], 41)
    rng = np.random.default_rng(2371)
    sh = np.stack([rng.permutation(labels) for _ in range(9999)])
    rows = []
    for key in ("vision_spatial", "vision_global", "pixels"):
        train = matrices(a.study, "training", 32, key)
        test = matrices(a.study, "test", 41, key)
        # Equal class sizes make the midpoint independent of the assignment.
        gram = (test - train.mean(axis=0)) @ train.T
        predictions = gram @ (2 * labels - 1)
        for control, lab in (
            (0, labels),
            (1, np.random.default_rng(173).permutation(labels)),
        ):
            ref = {
                (r["history"], int(r["rank"])): int(r["selected"])
                for r in scores
                if r["representation"] == key and int(r["shuffled"]) == control
            }
            replay = (gram @ (2 * lab - 1)) > 0
            cached = np.array(
                [ref[h, n] for h in ("plain", "gather") for n in range(1, 42)]
            )
            if not np.array_equal(replay, cached):
                raise ValueError("Original photograph decision failed replay")
        count = int(np.sum((predictions > 0) == truth))
        null = (((2 * sh - 1) @ gram.T > 0) == truth).sum(axis=1)
        # Average ranks assign half credit to tied scores.
        auc = (rankdata(predictions)[truth == 1].sum() - 41 * 42 / 2) / 41**2
        loo = 0
        for i in range(32):
            hold = [i, i + 32]
            keep = np.ones(64, dtype=bool)
            keep[hold] = False
            mu = [train[keep & (labels == k)].mean(axis=0) for k in (0, 1)]
            choice = (train[hold] - (mu[0] + mu[1]) / 2) @ (mu[1] - mu[0])
            loo += int(np.sum((choice > 0) == labels[hold]))
        rows.append(
            {
                "representation": key,
                "test_correct": count,
                "test_n": 82,
                "test_auc": float(auc),
                "donor_crossfit": loo,
                "donor_n": 64,
                "shuffled_median": float(np.median(null)),
                "shuffled_025": float(np.quantile(null, 0.025)),
                "shuffled_975": float(np.quantile(null, 0.975)),
                "p_upper": (int(sum(null >= count)) + 1) / 10000,
            }
        )
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("out", type=Path)
    run(p.parse_args())
