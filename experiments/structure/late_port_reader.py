"""Restrict the typed predictor to final untyped panel layouts and re-optimize only roles."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from scipy.optimize import Bounds, LinearConstraint, milp

from experiments.structure import draw_port_panels as drawing

base = drawing.base
model = drawing.model
STUDY = model.STUDY + "/late"
SPEC = Path("docs/late-port-reader.md")
LAYOUT = "73ea7d8a0316b50100697c93b5d2a20c11d3d8847a0943cd3327d9e7de7c2bdf"
METHODS = ("local", "late", "shift", "repeat")


def protocol(features, paired):
    return {
        "model": model.protocol(features, paired),
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "plans": LAYOUT,
        "adapter": digest(Path(drawing.__file__)),
    }


def tables(raw, w):
    lookup = defaultdict(list)
    local = defaultdict(lambda: defaultdict(list))
    for (p, v), ids in sorted(raw.items()):
        scores = w[:, sorted(ids)].sum(1)
        lookup[p, model.untyped(v)].append((v, scores))
        for key, _, rev in model.contacts(p, v):
            if not rev:
                local[key[:4]][key[4]].append(scores)
    return lookup, {
        a: {c: np.round(np.sum(z, axis=0), 9) for c, z in b.items()}
        for a, b in local.items()
    }


def independent(plan, bank, local, i):
    out = []
    for (p, q, _), idx in sorted(model.image.groups(plan["stitches"]).items()):
        for pos, (j, rev) in enumerate(idx, 1):
            key = (p, q, pos, plan["stitches"][j][2])
            if j != len(out) or rev:
                raise ValueError("Unexpected address order")
            values = local[key]
            c = min(values, key=lambda a: (-values[a][i], a))
            out.append(model.image.emit(c, bank[key][1][c], 0))
    return out


def agree(plan, bank, lookup, i):
    panels, _ = model.extract(drawing.skeleton(plan))
    options = []
    value = []
    old_score = 0.0
    seen = 0
    for p, v in sorted(panels.items()):
        for state, scores in lookup[p, model.untyped(v)]:
            options.append((p, state))
            value.append(round(float(scores[i]), 9))
            if v == state:
                old_score += value[-1]
                seen += 1
    if len(options) < len(panels):
        raise ValueError("Missing training option")
    constraints = (
        *model.matrix(options),
        LinearConstraint(np.ones(len(options)), len(panels), len(panels)),
    )
    z = milp(
        -np.array(value),
        integrality=1,
        bounds=Bounds(0.0, 1.0),
        constraints=constraints,
        options={"node_limit": 2000, "mip_rel_gap": 0.0},
    )
    if not z.success:
        return None, {"status": int(z.status)}
    selected = [options[j] for j in np.flatnonzero(z.x > 0.5)]
    out = model.assemble(selected, bank, True)
    if len(selected) != len(panels) or any(
        plan[k] != out[k] for k in ("slots", "stitches")
    ):
        raise ValueError("Late reader changed layout")
    gap = None if seen != len(panels) else round(float(-z.fun - old_score), 8)
    return out["operations"], {"status": 0, "gap": gap}


def predict(plans, bank, table, i, nq):
    lookup, local = table
    plan = plans["plain"]
    out = {"codes": {}, "proof": {}}
    if "failure" in plan or "failure" in plans["typed"]:
        raise ValueError("Unexpected S57 rejection")
    out["codes"]["local"] = independent(plan, bank, local, i)
    for m, p, j in [
        ("late", plan, i),
        ("shift", plan, (i + 1) % nq),
        ("repeat", plans["typed"], i),
    ]:
        codes, proof = agree(p, bank, lookup, j)
        if m == "repeat" and (
            codes is None or proof["gap"] is None or abs(proof["gap"]) > 1e-5
        ):
            raise ValueError("Typed optimum drift")
        out["codes"][m] = codes if codes is not None else independent(p, bank, local, j)
        out["proof"][m] = proof
    return out


def run(features, root, paired, tower, cells, first, published):
    private(root)
    if first and published:
        raise ValueError("Full replay only")
    src = drawing.sources(features, root, paired)
    if digest(src[0] / "all/done.json") != LAYOUT:
        raise ValueError("Layout drift")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
    if first:
        raw, bank = model.train(paired, 128)
        tables(raw, np.ones((1, 128)) / 128)
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    if published:
        base.check(out, "all")
    k = model.image.kernel(features, tower, cells, 10000)
    w = model.image.weights(k, np.arange(10000), np.arange(10000, len(k)))
    del k
    raw, bank = model.train(paired, 10000)
    table = tables(raw, w)
    part = "first" if first else "all"
    files = {}
    for i in PILOT if first else range(1, 501):
        f = out / f"case_{i:03d}.json"
        plan = checked(*src, i)["plans"]
        obj = {
            "rank": i,
            "source": digest(out / "protocol.json"),
            "input": src[1][f.name],
            **predict(plan, bank, table, i - 1, len(w)),
        }
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Different result")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        if i % 50 == 0:
            print(i, flush=True)
    if not published:
        finish(out, part, files)
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("features", "root", "paired", "tower", "cells"):
        p.add_argument(key, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
