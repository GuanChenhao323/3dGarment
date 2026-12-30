"""Recompute feasible plans and independent relative costs without rerunning integer search."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import crossed_sets as cross

pred = cross.pred
dec = pred.dec
store = pred.store


def costs(search, picks, z):
    # Only panel slots and endpoints co-present in this solution contribute
    # to the conditional score. Compute that score directly from local logits.
    ids = search.offsets[:-1] + np.asarray(picks)
    loss = np.logaddexp.reduceat(z, search.offsets[:-1]) - z[ids]
    roster = {
        k[0] for k, n in zip(search.keys, picks, strict=True) if len(k) == 1 and n
    }
    include = np.array([len(k) == 1 or set(k) <= roster for k in search.keys])
    if any(not a and n for a, n in zip(include, picks, strict=True)):
        raise ValueError("Selected link with missing endpoint")
    return np.array([loss.sum(), loss[include].sum()])


def audit(reader, i, plans):
    scores = {}
    for arm, v in plans.items():
        k = "joint" if arm == "joint" else "both"
        raw, merged = [a[i - 1] for a in reader.scores[k]]
        dec.check(reader.search, reader.bank, v, raw, merged)
        if "actions" not in v:
            if v["failure"] != "node_limit":
                raise ValueError("Unexpected rejection")
            continue
        both = reader.scores["both"][1][i - 1].astype(float)
        joint = reader.scores["joint"][1][i - 1].astype(float)
        u, b = costs(reader.search, v["picks"], both)
        j = costs(reader.search, v["picks"], joint)[0]
        if arm == "both" and abs(b - v["conditional_nll"]) > 1e-5:
            raise ValueError("Bad conditional cost")
        scores[arm] = np.array([j, u, b])
    for column, arm in enumerate(("joint", "untreated", "both")):
        if arm in scores and any(
            s[column] < scores[arm][column] - 1e-5 for s in scores.values()
        ):
            raise ValueError("A cheaper sealed rival exists")
    return scores


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, trained, plans):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.private(root)
    m, scores, paired = pred.load_bank(
        root, features, data, serial, plain, tower, cells, trained
    )
    reader = cross.Reader(m, scores)
    src = read(root / pred.STUDY / "protocol.json")
    if (
        src["fit"] != trained
        or src["paired"] != paired
        or src["code"] != digest(Path(pred.__file__))
        or src["spec"] != digest(pred.fit.SPEC)
        or src["archives"] != {pred.original.STUDY: pred.CONTROL}
    ):
        raise ValueError("Changed predictions")
    inputs = {
        k: store.old.bind(root / k, h)
        for k, h in {**src["archives"], pred.STUDY: plans}.items()
    }
    totals = {k: 0 for k in ("joint", "untreated", "both")}
    for i in range(1, 501):
        j, b = [store.old.checked(root / k, v, i) for k, v in inputs.items()]
        if b["input"][pred.original.STUDY] != inputs[pred.original.STUDY][
            f"case_{i:03d}.json"
        ] or set(b["plans"]) != {"untreated", "both"}:
            raise ValueError("Different order")
        for k in audit(reader, i, {"joint": j["plans"]["joint"], **b["plans"]}):
            totals[k] += 1
    print(plans, totals, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in pred.fit.height.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    for k in ("trained", "plans"):
        p.add_argument(k)
    run(**vars(p.parse_args()))
