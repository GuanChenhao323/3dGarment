"""Cross image kernels in autonomous layout generation and directed seam prediction."""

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
STUDY = model.STUDY + "/visual_cross"
SUPPLIED = STUDY + "_given"
SPEC = Path("docs/visual-cross.md")
PRED = "7f78525c7b84a91af0b27f7ab9ae025e5ef4ef67c843c91338cf4f759e16bf32"
FIXED = "f9b8e1277e164489bc26796dc4248c945714f58dee757e9925c685e89a50d397"
LAYOUTS = ("mean", "cells", "vision", "product", "square")
ARMS = (*LAYOUTS, "shift")
search = direct.src.search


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


def combine(a, b, m):
    if a.shape != b.shape:
        raise ValueError("Image count mismatch")
    if m == "cells":
        return a
    if m == "vision":
        return b
    if m == "product":
        return a * b
    if m in ("mean", "square"):
        z = a + b
        z *= 0.5
        if m == "square":
            z *= z
        return z
    raise ValueError("Unknown visual kernel")


def kernels(features, tower, cells, n):
    vis = model.image.vis
    grid, vision = vis.load(features, tower, cells, n, n == 128)
    a = vis.x.kernel(grid, 6)
    b = vis.x.kernel(vision, 4)
    del grid, vision
    for m in LAYOUTS:
        k = combine(a, b, m)
        w = model.image.weights(k, np.arange(n), np.arange(n, len(k)))
        del k
        if not np.isfinite(w).all():
            raise ValueError("Invalid weights")
        yield m, w


def build(features, paired, tower, cells):
    for _, w in kernels(features, tower, cells, 128):
        if w.shape != (16, 128):
            raise ValueError("Wrong pilot")
    print("pilot weights ok", flush=True)
    raw, bank = model.train(paired, 10000)
    opts = sorted({(p, model.untyped(v)) for p, v in raw})
    table = direct.examples(raw, 10000)
    if (
        len(opts) != 3318
        or set(table) != set(bank)
        or sum(map(len, table.values())) != 301662
    ):
        raise ValueError("Training drift")
    states, _, pairs = search.factorize(opts)
    cyclic = (states, [beam.cycle(v) for _, v in opts] + [None] * len(states), pairs)
    scores = {}
    models = {}
    for m, w in kernels(features, tower, cells, 10000):
        print("fit", m, w.shape, flush=True)
        scores[m] = direct.src.src.prior.fit.ring.fit(raw, w, opts)["plain"]
        models[m] = {
            key: direct.Conditional(samples, w) for key, samples in table.items()
        }
    prices = {m: search.prices(scores[m], cyclic) for m in LAYOUTS}
    return bank, opts, models, cyclic, scores, prices


def issue(items, i, bank, models):
    ops = {m: [] for m in ARMS}
    for key, x, rev in items:
        for m in LAYOUTS:
            votes = models[m][key].vote(x, i - 1)
            c = votes[2]
            ops[m].append(model.image.emit(c, bank[key][1][c], rev))
            if m == "product":
                side = votes[-1]
                ops["shift"].append(model.image.emit(side, bank[key][1][side], rev))
    return ops


def example(i, a, view, bank, opts, models, cyclic, scores, prices):
    if view is not None:
        ops = issue(given.placements(view), i, bank, models)
        if a["missing"] or ops["mean"] != a["ops"]["adjacent"]:
            raise ValueError("Supplied control mismatch")
        return {"rank": i, "ops": ops}
    outputs = {}
    for m in LAYOUTS:
        rows, n, cap = search.search(
            cyclic, scores[m][i - 1], prices[m][i - 1], k=1, limit=20000
        )
        ids = rows[0][1] if rows else []
        selected = [opts[t] for t in ids]
        items = [(key, x, 0) for key, x, _ in direct.describe(selected)]
        ops = issue(items, i, bank, models)
        if m == "mean":
            old = a["outputs"][a["indexes"]["flat"][0]]
            if ids != old["ids"] or ops["mean"] != direct.emit(
                [k for k, _, _ in items], old["roles"]["adjacent"], bank
            ):
                raise ValueError("Changed autonomous control")
        outputs[m] = {
            "ids": ids,
            "score": rows[0][0] if rows else None,
            "nodes": n,
            "limit": int(cap),
            "ops": ops,
        }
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
