"""Fit single-coordinate and clearance-length rules on the same native placement pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json


def examples(folder, ids):
    rows = []
    for gid in ids:
        doc = json.loads((folder / (gid.split("__")[-1] + ".json")).read_text())
        if doc["id"] != gid:
            raise ValueError("Wrong observation")
        rows.append([doc["observations"][k] for k in ("gather", "error")])
    return np.asarray(rows)


def measures(x):
    return {
        "horizontal": x[:, :, 0],
        "height": x[:, :, 1],
        "depth": x[:, :, 2],
        "distance": np.linalg.norm(x, axis=2),
    }


def assess(pred):
    correct = pred == np.array([True, False])
    return dict(
        both=int(correct.all(axis=1).sum()),
        gather=int(correct[:, 0].sum()),
        error=int(correct[:, 1].sum()),
    )


def run(a):
    model = json.loads((a.first / "model.json").read_text())
    if digest(a.first / "model.json") != digest(a.second / "model.json"):
        raise ValueError("Different training fit")
    a.out.mkdir(exist_ok=True, parents=True)
    rules = {}
    for name, vals in measures(examples(a.first, model["ids"])).items():
        obs = np.unique(vals)
        cuts = [
            np.nextafter(obs[0], -np.inf),
            *((obs[:-1] + obs[1:]) / 2),
            np.nextafter(obs[-1], np.inf),
        ]
        candidates = []
        for sign in (1, -1):
            for cut in cuts:
                performance = assess(sign * (vals - cut) > 0)
                candidates.append(
                    (
                        performance["both"],
                        performance["gather"] + performance["error"],
                        -abs(cut - np.median(obs)),
                        sign,
                        float(cut),
                    )
                )
        n, acc, _, sgn, cut = max(candidates)
        rules[name] = dict(sign=sgn, cut=cut, both=n, individual=acc)
    best = max(rules, key=lambda n: (rules[n]["both"], rules[n]["individual"]))
    record_json(
        a.out / "rules.json",
        {
            "model": digest(a.first / "model.json"),
            "source": digest(Path(__file__)),
            "rules": rules,
            "selected": best,
        },
    )
    seen = set(model["ids"])
    results = {}
    for name, folder in (("first", a.first), ("second", a.second)):
        ids = list(json.loads((folder / "test.json").read_text())["rows"])
        if seen.intersection(ids):
            raise ValueError("Overlapping test design")
        seen.update(ids)
        obs = examples(folder, ids)
        values = measures(obs)
        predictor = ((obs - model["center"]) / model["scale"]) @ model[
            "weights"
        ] + model["bias"] > 0
        stats = {"logistic": assess(predictor)}
        if (
            stats["logistic"]["both"]
            != json.loads((folder / "test.json").read_text())["both"]
        ):
            raise ValueError("Wrong fitted model replay")
        for n, r in rules.items():
            stats[n] = assess(r["sign"] * (values[n] - r["cut"]) > 0)
        results[name] = {"n": len(ids), "results": stats}
    record_json(
        a.out / "test.json", {"rules": digest(a.out / "rules.json"), "cohorts": results}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("first", "second", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
