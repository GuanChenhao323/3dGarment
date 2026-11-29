"""Test whether the avatar pose explains the sleeve placement clearance in GarmentCode."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from compare_cap_placement_rules import assess, examples
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json


def read(path):
    return json.loads(path.read_text())


def measurements(ids, placement, cohort, dataset):
    expected = []
    for gid in ids:
        batch, body, sid = gid.split("__")
        source = dataset / batch / body / sid / (sid + "_body_measurements.yaml")
        row = read(cohort / (sid + ".json"))
        if row["id"] != gid or digest(source) != row["inputs"][1]:
            raise ValueError("Body provenance mismatch")
        angle = float(yaml.safe_load(source.read_text())["body"]["arm_pose_angle"])
        # Native bodice.add_sleeves uses gap = -1 - angle/10 in centimetres.
        expected.append(abs(10 + angle))
    return np.linalg.norm(examples(placement, ids), axis=2), np.array(expected)


def scores(distance, gap, train_median):
    return {
        "distance": distance,
        "median_gap": np.abs(distance - train_median),
        "pose_gap": np.abs(distance - gap[:, None]),
    }


def fit(values):
    unique = np.unique(values)
    boundaries = np.r_[
        np.nextafter(unique[0], -np.inf),
        (unique[:-1] + unique[1:]) / 2,
        np.nextafter(unique[-1], np.inf),
    ]
    candidates = []
    for t in boundaries:
        perf = assess(values <= t)
        candidates.append((perf["both"], perf["gather"] + perf["error"], -t))
    return float(-max(candidates)[2])


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    model = read(a.training / "model.json")
    train_ids = sorted(model["ids"])
    distance, gap = measurements(train_ids, a.training, a.train_cohort, a.dataset)
    median = float(np.median(gap))
    cuts = {name: fit(v) for name, v in scores(distance, gap, median).items()}
    record_json(a.out / "protocol.json", {
        "source": digest(Path(__file__)), "training_model": digest(a.training / "model.json"),
        "training_cohort": digest(a.train_cohort / "summary.json"), "cut_mm": cuts,
        "median_train_gap_mm": median, "training_ids": train_ids,
        "native_placement": digest(a.native / "assets/garment_programs/bodice.py"),
        "expected_gap_mm": "abs(10 + avatar arm pose angle in degrees)",
    })
    seen = set(train_ids)
    for cohort_name, placement, cohort in a.test:
        placement, cohort = Path(placement), Path(cohort)
        base = read(placement / "test.json")["rows"]
        ids = sorted(base)
        if not ids or seen.intersection(ids) or model != read(placement / "model.json"):
            raise ValueError("Empty cohort, cohort overlap or changed placement fit")
        seen.update(ids)
        distance, gap = measurements(ids, placement, cohort, a.dataset)
        values = scores(distance, gap, median)
        pred = {k: v <= cuts[k] for k, v in values.items()}
        pred["logistic"] = np.array([base[i] for i in ids], dtype=bool)
        # A fixed offset in hash order pairs each garment with a different body's record.
        # Some avatars can have the same pose. Report the actual gap change.
        order = sorted(range(len(ids)), key=lambda i: hashlib.sha256(ids[i].encode()).digest())
        wrong = gap.copy()
        wrong[order] = np.roll(gap[order], 1)
        pred["shuffled_pose"] = np.abs(distance - wrong[:, None]) <= cuts["pose_gap"]
        record_json(a.out / (cohort_name + ".json"), {
            "cohort": digest(cohort / "summary.json"), "placement": digest(placement / "test.json"),
            "n": len(ids), "outcomes": {k: assess(v) for k, v in pred.items()},
            "shuffled_gap_mean_change_mm": float(np.abs(gap - wrong).mean()),
            "rows": {gid: {"distances_mm": distance[i].tolist(), "expected_gap_mm": gap[i],
                           "decisions": {k: v[i].astype(int).tolist() for k, v in pred.items()}}
                     for i, gid in enumerate(ids)},
        })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("training", "train-cohort", "dataset", "native", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--test", nargs=3, action="append", required=True,
                   metavar=("NAME", "PLACEMENT", "COHORT"))
    run(p.parse_args())
