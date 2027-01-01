"""Re-solve an image plan with the panel members of one ranked group present."""

import argparse
from copy import copy
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read
from scipy.sparse import csc_matrix, vstack

from experiments.structure import rank_repeated_presence as ranking
from experiments.structure import repeated_presence as pred

SPEC = Path("docs/forced-panel-groups.md")
STUDY = "forced_panel_groups"
DRAW = "f2c2e39101e58bee9b0b6405050aa17e38a9aa47e0589667322d28be68a53ff8"
store = pred.store


def restrict(search, members):
    if (
        len(set(members)) != len(members)
        or len(members) < 2
        or any(not 0 <= j < len(search.keys) or not search.panels[j] for j in members)
    ):
        raise ValueError("Expected distinct panel slots")
    d = copy(search)
    skip = search.offsets[np.asarray(members)]
    row = csc_matrix(
        (np.ones(len(skip)), (np.zeros(len(skip), dtype=int), skip)),
        shape=(1, len(search.ind)),
    )
    d.A = vstack((search.A, row), format="csc")
    d.lo = np.r_[search.lo, 0.0]
    d.hi = np.r_[search.hi, 0.0]
    return d


def solve(search, members, fine, broad):
    d = restrict(search, members)
    # Each required slot must choose one nonempty option. Remove its cheapest
    # cost from every admissible alternative to tighten the enumeration cap.
    adjusted = fine.copy()
    for j in members:
        sl = slice(d.offsets[j] + 1, d.offsets[j + 1])
        adjusted[sl] -= adjusted[sl].min()
    ids, err = d.next_plan(adjusted, np.empty((0, len(fine))), 0.0)
    if err:
        return {"failure": err}
    v = d.unpack(ids, fine, broad)
    if any(not v["picks"][j] for j in members):
        raise ValueError("Skip allowed")
    v["regret"] = v.pop("fine")
    v["mismatch"] = 0
    return v


def candidates(search, bank, raw, z, old, groups, odds):
    pred.dec.check(search, bank, old, raw, z)
    order = ranking.rank(groups, search.keys, old["picks"], odds, True)
    fine, broad = search.costs(z)
    result = []
    for g in order[:3]:
        members = [j for j in groups[g] if search.panels[j]]
        v = solve(search, members, fine, broad)
        if "failure" not in v:
            v = pred.dec.attach(search, v, bank, raw)
            pred.dec.check(search, bank, v, raw, z)
            if v["regret"] + 1e-5 < old["regret"]:
                raise ValueError("Better than free optimum")
        result.append({"group": g, "plan": v})
    return {"choices": result, "eligible": len(order)}


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.private(root)
    cfg = read(root / pred.STUDY / "protocol.json")
    m, scores, h = pred.base.load_bank(
        root, features, data, serial, plain, tower, cells, pred.FIT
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
    raw, z = scores["height"]
    if cfg["keys"] != m["keys"] or cfg["archives"] != {pred.base.STUDY: pred.CONTROL}:
        raise ValueError("Training or control drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": {pred.STUDY: DRAW, pred.base.STUDY: pred.CONTROL},
        "paired": h,
        "base": digest(root / pred.STUDY / "protocol.json"),
        "modules": [
            digest(Path(t.__file__))
            for t in (ranking, pred, store, pred.dec, pred.base)
        ],
    }

    def process(i, items, sig):
        a, b = items
        if a["input"][pred.base.STUDY] != sig[pred.base.STUDY]:
            raise ValueError("Mismatched inputs")
        return candidates(
            search,
            m["bank"],
            raw[i - 1],
            z[i - 1],
            b["plans"]["height"],
            cfg["groups"],
            a["odds"],
        )

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in pred.base.fit.ARGS:
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
