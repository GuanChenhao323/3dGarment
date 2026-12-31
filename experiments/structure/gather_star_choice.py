"""Build learned and null star groupings on autonomous drawings before grading."""

import argparse
import math
from collections import defaultdict
from pathlib import Path

from anonymous_pattern import name
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import draft_amounts as prev
from experiments.structure import fit_gather_stars as fit

STUDY = "gather_star_choice"
TRAIN = "db615f815664bde4815dae252bf846caa467453236b1f383443e65ad462dab1e"
store = prev.store
ARMS = ("median", "learned", "equal", "shift")
ARCHIVES = prev.ARCHIVES


def stars(keys, lookup):
    left = set(keys)
    result = []
    while left:

        def rank(x):
            return (
                -sum(y in left for y in lookup.get(x, {})),
                -sum(v[2] for y, v in lookup.get(x, {}).items() if y in left),
                x,
            )

        root = min(left, key=rank)
        left.remove(root)
        kids = sorted(left.intersection(lookup.get(root, {})))
        result.append((root, [(y, *lookup[root][y][:2]) for y in kids]))
        left.difference_update(kids)
    return result


def apply(base, rows, method):
    ops = list(base)
    for star in rows:
        r = star["p"]
        for child in star["children"]:
            value = (
                r
                if method == "equal"
                else min(3.0, max(1.1, math.exp(child["a"] * math.log(r) + child["b"])))
            )
            for i in child["ids"]:
                ops[i] = [*base[i][:2], value]
    return ops


def generate(s, bank, lookup, items, sig):
    h, d, v = items
    plan, _ = prev.role.archive.source([h, d], sig)
    if v["input"] != {k: sig[k] for k in prev.role.archive.INPUTS}:
        raise ValueError("Unpaired")
    base = v["commands"]["fused_graph"]
    masks = sorted(
        k[0] for k, j in zip(s.keys, plan["picks"], strict=True) if len(k) == 1 and j
    )
    names = {name(i): k for i, k in enumerate(masks)}
    slots = defaultdict(list)
    for idx, pos in prev.role.positions(s, plan).items():
        t = prev.identify(bank, idx, [base[i] for i in pos])
        for i, c in zip(pos, bank[idx][t][0], strict=True):
            if c >= 5:
                _, u, _ = base[i]
                a, b, _ = plan["stitches"][i]
                key = tuple(names[x[0]] for x in ((a, b) if u == 0 else (b, a)))
                slots[key].append(i)

    def node(key):
        p = {base[i][2] for i in slots[key]}
        if len(p) != 1:
            raise ValueError("Nonunique source estimate")
        return {"pair": key, "ids": slots[key], "p": next(iter(p))}

    graphs = {
        k: [
            {**node(x), "children": [{**node(y), "a": a, "b": b} for y, a, b in kids]}
            for x, kids in stars(slots, z)
        ]
        for k, z in lookup.items()
    }
    ops = {
        k: apply(base, graphs["learned" if k == "equal" else k], k) for k in ARMS[1:]
    }
    return {
        "graphs": graphs,
        "operations": {"median": base, **ops},
        "pairs": len(slots),
        "variable": sum(map(len, slots.values())),
    }


def run(root, full, published):
    path = root / fit.STUDY / "all.json"
    bank = root / "regional_fit/all/done.json"
    history = read(root / fit.STUDY / "protocol.json")
    if not (
        digest(path) == TRAIN
        and digest(bank) == prev.old.BANK
        and history["spec"] == digest(fit.SPEC)
        and history["code"] == digest(Path(fit.__file__))
        and history["paired"]
        == read(root / prev.role.STUDY / "protocol.json")["paired"]
    ):
        raise ValueError("Training drift")
    m = read(bank)
    s = prev.old.pred.decoder(m)
    lookup = {k: defaultdict(dict) for k in fit.MODES}
    for k, values in read(path)["links"].items():
        for a, b, *z in values:
            lookup[k][tuple(a)][tuple(b)] = z
    tag = {
        "archives": ARCHIVES,
        "fit": TRAIN,
        "code": digest(Path(__file__)),
        "bank": prev.old.BANK,
        "spec": history["spec"],
        "paired": history["paired"],
        "modules": [
            digest(Path(x.__file__)) for x in (prev, prev.role, prev.old, store, fit)
        ],
        "helpers": signature(
            ("read_bundle_roles", "anonymous_pattern", "boundary_bundles")
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: generate(s, m["bank"], lookup, items, sig),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
