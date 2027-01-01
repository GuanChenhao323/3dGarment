"""Use the directed objective without changing the predicted number of stitches."""

import argparse
from copy import copy
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import expected_seam_edits as pred

SPEC = Path("docs/expected-seam-count.md")
STUDY = "expected_seam_count"
DRAW = "7f88206ffa76d6eab44dd0ffac12177b6ba4d5c1e4d6d0f53b2b226c4ef26fc2"
store = pred.store


def restrict(search, count):
    d = copy(search)
    d.lo, d.hi = search.lo.copy(), search.hi.copy()
    row = search.start - 1
    if not np.array_equal(
        search.A.getrow(row).toarray().ravel(), search.classes * (~search.is_panel)
    ):
        raise ValueError("Stitch count row changed")
    d.lo[row] = d.hi[row] = count
    return d


def choose(search, bank, typed, edge, plans):
    score, roles = typed
    late, joint = plans["late"], plans["joint"]
    pred.dec.check(search, bank, late, roles, edge)
    pred.dec.check(search, bank, joint, roles, score)
    wanted = len(late["stitches"])

    def total(p):
        return float(score[search.offsets[:-1] + np.array(p["picks"])].sum())

    if wanted == len(joint["stitches"]):
        result = joint
        reuse = 1
    else:
        reuse = 0
        constrained = restrict(search, wanted)
        fine, broad = search.costs(score)
        ids, error = constrained.next_plan(fine, np.empty((0, len(fine))), 0.0)
        if error:
            return {"reuse": reuse, "plan": {"failure": error}}
        proposal = constrained.unpack(ids, fine, broad)
        proposal["regret"] = proposal.pop("fine")
        proposal["mismatch"] = 0
        result = pred.dec.attach(search, proposal, bank, roles)
        pred.dec.check(search, bank, result, roles, score)
    if (
        len(result["stitches"]) != wanted
        or not total(late) - 1e-5 <= total(result) <= total(joint) + 1e-5
    ):
        raise ValueError("Not between feasible and relaxed scores")
    return {
        "plan": result,
        "reuse": reuse,
        "benefit": total(result) - total(late),
        "cost": total(joint) - total(result),
    }


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.private(root)
    cfg = read(root / pred.STUDY / "protocol.json")
    m, scores, h = pred.base.load_bank(
        root, features, data, serial, plain, tower, cells, pred.prev.FIT
    )
    if not (
        h == cfg["paired"] == digest(paired / "paired.json")
        and cfg["code"] == digest(Path(pred.__file__))
    ):
        raise ValueError("Changed inputs")
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    search = pred.dec.Search(keys, vocab)
    values = pred.utilities(
        search,
        m["bank"],
        scores["height"][0][: 500 if full else 8],
        np.array(m["parent"]),
    )
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": {pred.STUDY: DRAW},
        "paired": h,
        "base": digest(root / pred.STUDY / "protocol.json"),
    }

    def process(i, items, sig):
        return choose(
            search,
            m["bank"],
            tuple(q[i - 1] for q in values["joint"]),
            values["edge"][0][i - 1],
            items[0]["plans"],
        )

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in pred.base.fit.ARGS:
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
