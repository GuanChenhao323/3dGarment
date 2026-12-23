"""Separate slack, kind and donor decisions over sealed sewing layouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import predict_adjacent_roles as direct
from experiments.structure import predict_supplied_roles as given
from sewable.gen.train import target_of

base, model, beam = direct.base, direct.model, direct.beam
STUDY = model.STUDY + "/role_tree"
SUPPLIED = STUDY + "_given"
SPEC = Path("docs/role-tree.md")
PRED = "7f78525c7b84a91af0b27f7ab9ae025e5ef4ef67c843c91338cf4f759e16bf32"
FIXED = "f9b8e1277e164489bc26796dc4248c945714f58dee757e9925c685e89a50d397"
ARMS = ("direct", "pooled", "type", "tree", "three", "structure", "shift")
PLANS = ("flat", "star")
ROOT = (0, 1, 2, 3, 4)
SLACK = (1, 2, 3, 4)
EASE = (1, 2)
GATHER = (3, 4)


def protocol(features, paired, supplied=False):
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "parent": direct.protocol(features, paired),
        "parent_hash": PRED,
    }
    if supplied:
        stamp.update(given=given.protocol(features, paired), fixed=FIXED)
    return stamp


def choose(scores, groups):
    candidates = []
    for g in groups:
        active = [scores[c] for c in g if c in scores]
        if active:
            candidates.append((-float(np.round(sum(active), 9)), g))
    if not candidates:
        raise ValueError("Unsupported decision")
    return min(candidates)[1]


def leaf(scores, g):
    return choose(scores, [(c,) for c in g])[0]


def decisions(nodes):
    root = nodes[ROOT]
    direct_code = leaf(root, ROOT)
    three = choose(root, ((0,), EASE, GATHER))
    ternary = 0 if three == (0,) else leaf(nodes[three], three)
    if choose(root, ((0,), SLACK)) == (0,):
        return direct_code, 0, 0, 0, ternary
    pooled = choose(root, (EASE, GATHER))
    kind = choose(nodes[SLACK], (EASE, GATHER))
    return (
        direct_code,
        leaf(root, pooled),
        leaf(root, kind),
        leaf(nodes[kind], kind),
        ternary,
    )


def fit_tree(samples, w):
    result = {}
    for group in (ROOT, SLACK, EASE, GATHER):
        subset = [s for s in samples if s[-1] in group]
        if subset:
            support = {s[-1] for s in subset}
            result[group] = next(
                (v for v in result.values() if set(v.codes) == support), None
            )
            if result[group] is None:
                result[group] = direct.Conditional(subset, w)
    return result


def score(node, x, i):
    if len(node.codes) == 1:
        return {node.codes[0]: 1.0}
    z = node.prior(x)[-1]
    if i is not None:
        z = z + node.residual[i, -1]
    if not np.isfinite(z).all():
        raise ValueError("Invalid score")
    return {c: float(z[c]) for c in node.codes}


def vote(tree, x, i):
    def at(j):
        return decisions({g: score(node, x, j) for g, node in tree.items()})

    codes = at(i)
    if codes[0] != tree[ROOT].vote(x, i)[2]:
        raise ValueError("Direct mismatch")
    return (*codes, at(None)[3], at((i + 250) % 500)[3])


def build(features, paired, tower, cells):
    raw, bank = model.train(paired, 10000)
    opts = sorted({(p, model.untyped(v)) for p, v in raw})
    k = model.image.kernel(features, tower, cells, 10000)
    w = model.image.weights(k, np.arange(10000), np.arange(10000, len(k)))
    del k
    table = direct.examples(raw, 10000)
    trees = {a: fit_tree(samples, w) for a, samples in table.items()}
    if set(trees) != set(bank) or sum(map(len, table.values())) != 301662:
        raise ValueError("Invalid training counts")
    return bank, opts, trees


def issue(items, i, bank, trees):
    result = {m: [] for m in ARMS}
    for key, x, rev in items:
        for m, c in zip(ARMS, vote(trees[key], x, i - 1), strict=True):
            result[m].append(model.image.emit(c, bank[key][1][c], rev))
    return result


def example(i, a, view, bank, opts, trees):
    if view is not None:
        ops = issue(given.placements(view), i, bank, trees)
        if a["missing"] or ops["direct"] != a["ops"]["adjacent"]:
            raise ValueError("Supplied direct mismatch")
        return {"rank": i, "ops": ops}
    outputs = {}
    for p in PLANS:
        item = a["outputs"][a["indexes"][p][0]]
        selected = [opts[t] for t in item["ids"]]
        items = [(key, x, 0) for key, x, _ in direct.describe(selected)]
        ops = issue(items, i, bank, trees)
        if ops["direct"] != direct.emit(
            [k for k, _, _ in items], item["roles"]["adjacent"], bank
        ):
            raise ValueError("Generated direct mismatch")
        outputs[p] = {"ids": item["ids"], "ops": ops}
    return {"rank": i, "outputs": outputs}


def run(features, root, paired, tower, cells, published):
    private(root)
    torch.set_num_threads(1)
    fit = build(features, paired, tower, cells)
    for supplied in (False, True):
        if supplied:
            base.check(root / STUDY, "all")
            ar = beam.src.archive(
                root, given.STUDY, given.protocol(features, paired), FIXED
            )
            rows = list(records(paired / "geometry.val.jsonl"))
            if len(rows) != 500 or any(r["split"] != "val" for r in rows):
                raise ValueError("Invalid cohort")
            views = [given.layout(json.loads(target_of(r))) for r in rows]
        else:
            ar = beam.src.archive(
                root, direct.STUDY, direct.protocol(features, paired), PRED
            )
            views = [None] * 500
        out = root / (SUPPLIED if supplied else STUDY)
        out.mkdir(exist_ok=True)
        stamp = protocol(features, paired, supplied)
        if not published:
            record_json(out / "protocol.json", stamp)
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol mismatch")
        for part, ids in (("first", PILOT), ("all", range(1, 501))):
            if part == "all":
                base.check(out, "first")
            if published:
                base.check(out, part)
            files = {}
            for i in ids:
                f = out / f"case_{i:03d}.json"
                z = example(i, checked(*ar, i), views[i - 1], *fit)
                z.update(input=ar[1][f.name], source=digest(out / "protocol.json"))
                if published or (part == "all" and i in PILOT):
                    if read(f) != z:
                        raise ValueError("Changed output")
                else:
                    record_json(f, z)
                files[f.name] = digest(f)
            if not published:
                finish(out, part, files)
            if read(out / part / "done.json")["files"] != files:
                raise ValueError("Changed receipt")
            print(out.name, part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "tower", "cells"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
