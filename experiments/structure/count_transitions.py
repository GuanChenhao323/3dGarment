"""Transfer local and joint multiplicity changes between predicted panel graphs."""

import argparse
import warnings
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read
from scipy.optimize import Bounds, LinearConstraint, milp
from seam_fragments import signature

from experiments.structure import repeated_presence as pred
from experiments.structure.count_challenge import pool

SPEC = Path("docs/count-transitions.md")
STUDY = "count_transitions"
ARMS = ("single", "connected", "whole")
store = pred.store
dec = pred.dec


def components(keys, change):
    left = list(change)
    while left:
        group = [left.pop()]
        nodes = set(keys[group[0][0]])
        for _ in group:
            for e in left.copy():
                k = keys[e[0]]
                if nodes.intersection(k):
                    nodes.update(k)
                    group.append(e)
                    left.remove(e)
        yield tuple(sorted(group))


def learn(keys, counts):
    panels = [j for j, k in enumerate(keys) if len(k) == 1]
    rosters = defaultdict(set)
    for row in counts:
        rosters[tuple(int(row[j]) for j in panels)].add(tuple(map(int, row)))
    actions = {k: set() for k in ARMS}
    for group in rosters.values():
        for u, v in permutations(sorted(group), 2):
            diff = tuple(
                (j, a, b) for j, (a, b) in enumerate(zip(u, v, strict=True)) if a != b
            )
            actions["whole"].add(diff)
            actions["connected"].update(components(keys, diff))
            actions["single"].update((e,) for e in diff)
    return {k: sorted(v) for k, v in actions.items()}


def rank(actions, keys, active, before, values):
    eligible = [
        a
        for a in actions
        if all(before[j] == x and set(keys[j]) <= active for j, x, y in a)
    ]
    return sorted(
        eligible, key=lambda a: (-sum(values[j, y] - values[j, x] for j, x, y in a), a)
    )


def force(s, cost, after):
    keep = s.classes == after[s.groups]
    idx = np.flatnonzero(keep)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        r = milp(
            cost[idx],
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(s.A[:, idx], s.lo, s.hi),
            options={"threads": 1, "node_limit": 2000, "mip_rel_gap": 0.0},
        )
    if r.status in (1, 2):
        return None, "limit" if r.status == 1 else "infeasible"
    if not r.success:
        raise ValueError("Solver failure")
    ids = idx[np.rint(r.x).astype(bool)]
    if (
        not np.array_equal(s.groups[ids], np.arange(len(s.keys)))
        or not np.array_equal(s.classes[ids], after)
        or abs(cost[ids].sum() - r.fun) > 1e-5
    ):
        raise ValueError("Changed count or cost")
    return ids, ""


def generate(s, bank, v, raw, z, actions, lookup):
    dec.check(s, bank, v, raw, z)
    ids = s.offsets[:-1] + np.asarray(v["picks"])
    before = s.classes[ids]
    active = set(v["slots"])
    cost, broad = s.costs(z)
    pooled = pool(s, z)
    values = {key: float(pooled[j]) for key, j in lookup.items()}
    order = {k: rank(actions[k], s.keys, active, before, values) for k in ARMS}
    choices = sorted({a for o in order.values() for a in o[:3]})
    plans = []
    for a in choices:
        after = before.copy()
        for j, x, y in a:
            after[j] = y
        plan, err = force(s, cost, after)
        if err:
            plans.append({"failure": err})
            continue
        p = s.unpack(plan, cost, broad)
        p["regret"] = p.pop("fine")
        p["mismatch"] = 0
        drawing = dec.attach(s, p, bank, raw)
        dec.check(s, bank, drawing, raw, z)
        if drawing["slots"] != v["slots"]:
            raise ValueError("Changed panels")
        plans.append(drawing)
    return {"order": order, "choices": choices, "plans": plans}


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
    z = z.astype(float)
    kk, vv, y, _ = pred.base.fit.reg.train_rows(data, paired, {"paired": h}, 10000)
    if (
        list(kk) != keys
        or list(map(len, vv)) != list(map(len, vocab))
        or not np.array_equal(search.classes, pred.dec.Search(kk, vv).classes)
    ):
        raise ValueError("Changed vocabulary")
    lookup = {
        (int(g), int(c)): j
        for j, (g, c) in enumerate(zip(search.groups, search.classes, strict=True))
    }
    actions = learn(keys, search.classes[y.numpy()])
    sizes = {k: len(v) for k, v in actions.items()}
    print(sizes, flush=True)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": h,
        "archives": {pred.base.STUDY: pred.CONTROL},
        "fit": pred.FIT,
        "sizes": sizes,
        "pool": digest(Path(__file__).with_name("count_challenge.py")),
        "modules": [
            digest(Path(v.__file__))
            for v in (pred, store, dec, pred.base, pred.base.fit)
        ],
        "helpers": signature(
            (
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "boundary_bundles",
                "anonymous_pattern",
                "plan_typed_links",
                "train_regional_programs",
            )
        ),
    }

    def process(i, items, sig):
        j = i - 1
        return generate(
            search,
            m["bank"],
            items[0]["plans"]["height"],
            raw[j],
            z[j],
            actions,
            lookup,
        )

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in pred.base.fit.ARGS:
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
