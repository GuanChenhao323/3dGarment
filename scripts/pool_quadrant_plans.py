"""Combine three spatial image models using only the sealed blind logits."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from decode_quadrant_plans import METHODS, evidence
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from seam_fragments import signature
from second_choice import solve

FROZEN = "d23317d0145f4c2c7baa065bbf7e1b8cc85b7dbc9f4e57b94513d84b565e550a"
POLICIES = ("product", "mixture")


def costs(search, z):
    z = np.asarray(z, dtype=float)
    if z.shape != (3, len(search.groups)) or not np.isfinite(z).all():
        raise ValueError("Wrong evidence")
    normal = np.logaddexp.reduceat(z, search.offsets[:-1], axis=1)
    logp = z - normal[:, search.groups]
    scores = {
        "product": logp.mean(0),
        "mixture": np.logaddexp.reduce(logp, axis=0) - np.log(3.0),
    }
    return {
        k: np.maximum.reduceat(v, search.offsets[:-1])[search.groups] - v
        for k, v in scores.items()
    }


def select(search, row):
    scopes = set()
    outputs = []
    z = []
    for k in METHODS:
        plan = row["plans"][k]
        scores = np.array(row["logits"][k])
        options = evidence(search, scores, plan)
        if options != row["options"][k]:
            raise ValueError("Different alternatives")
        selected = search.offsets[:-1] + np.array(plan["picks"])
        scopes.update(selected.tolist())
        for a, group in zip(search.offsets[:-1], options, strict=True):
            scopes.update(int(a) + i for i in group)
        outputs.append(selected)
        z.append(scores)
    keep = np.array(sorted(scopes))
    plans = {}
    for k, cost in costs(search, z).items():
        j = min(range(3), key=lambda i: cost[outputs[i]].sum())
        a = search.unpack(outputs[j], cost, cost)
        if a["actions"] != row["plans"][METHODS[j]]["actions"]:
            raise ValueError("Whole plan changed")
        plans[k + "_whole"] = {**a, "owner": METHODS[j]}
        ids = solve(search, keep, cost)
        if ids is None:
            plans[k] = {"failure": "node_limit"}
            continue
        b = search.unpack(ids, cost, cost)
        if b["fine"] > a["fine"] + 1e-5:
            raise ValueError("Lost whole optimum")
        plans[k] = {**b, "new": int(not any(np.array_equal(ids, i) for i in outputs))}
    return plans


def run(root, first):
    private(root)
    d = root / "quadrant_plans"
    m, idx = inputs(d, "all", "decode_quadrant_plans")
    fit = root / "quadrant_fit/all/done.json"
    if digest(fit) != m["fit"] or digest(d / "all/done.json") != FROZEN:
        raise ValueError("New inputs")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **m["helpers"],
            **signature(
                ("decode_quadrant_plans", "second_choice", "propose_bundle_graphs")
            ),
        },
        "plan": digest(Path("docs/quadrant-pool.md")),
        "plans": FROZEN,
        "paired": m["paired"],
    }
    a = read(fit)
    keys = list(map(tuple, a["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in choices]
        for k, choices in zip(keys, a["vocab"], strict=True)
    ]
    search = Search(keys, vocab)
    rows = []
    for i in PILOT if first else range(1, 501):
        plans = select(search, checked(d, idx, i))
        rows.append({"rank": i, "input": idx[f"case_{i:03d}.json"], "plans": plans})
        if i % 100 == 0:
            print("pooled", i, flush=True)
    seal(root / "quadrant_pool", meta, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
