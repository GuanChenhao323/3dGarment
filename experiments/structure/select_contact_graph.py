"""Select frozen multigraphs by predicted agreement on image-conditioned fields."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix

from experiments.structure import evaluate_walk as base
from experiments.structure import grade_ranked_contacts as stage
from sewable.gen.stitch_program import compact

model = stage.model
graphs = stage.graphs
spatial = graphs.src.model
x = model.x
STUDY = "select_contact_graph"
SPEC = Path("docs/select-contact-graph.md")
TASKS = ("pair", "degree", "star")
METHODS = (*TASKS, "shift", "original")


def weights(k, n):
    system = k[:n, :n].copy(order="F")
    system.flat[:: n + 1] += 0.05
    rhs = np.column_stack([np.ones(n), k[:n, n:]])
    z = cho_solve(
        cho_factor(system, overwrite_a=True, check_finite=False),
        rhs,
        check_finite=False,
    )
    w = z[:, 1:] + z[:, :1] * ((1 - z[:, 1:].sum(0)) / z[:, 0].sum())
    if not np.isfinite(w).all() or not np.allclose(w.sum(0), 1):
        raise ValueError("Bad intercept")
    return w


def tokens(names, links):
    """Omit constant all-absent scores. Emit the slot and its positive class."""
    v = model.options(names, links)
    return [
        *((0, (p,), 1) for p in sorted(names)),
        *((0, pair, count) for pair, count in sorted(links.items()) if count),
        *((1, (p,), d) for (p, d), _ in v),
        *((2, (p,), star) for _, (p, star) in v),
    ]


def regress(k, n, train):
    # Delta against the default state is 1{actual=value} + 1{observed} - 1.
    cols = {}
    entries = []
    for i, (names, links) in enumerate(train):
        for tag, key, value in tokens(names, links):
            for v in (None, value):
                j = cols.setdefault((tag, key, v), len(cols))
                entries.append((i, j))
    a, b = zip(*entries, strict=True)
    labels = csr_matrix((np.ones(len(a)), (a, b)), shape=(n, len(cols)))
    values = labels.T @ weights(k, n)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite scores")
    return cols, values


def score(obj, fit, i):
    cols, values = fit
    z = [0.0] * 3
    for tag, key, value in tokens(*x.unpack(obj)):
        a, b = (cols.get((tag, key, v)) for v in (None, value))
        z[tag] += (
            (values[a, i] if a is not None else 0.0)
            + (values[b, i] if b is not None else 0.0)
            - 1.0
        )
    return [float(v) for v in z]


def fit(features, paired, tower, cells, n):
    smoke = n == 128
    xs = spatial.load(features, tower, cells, n, smoke)
    k = x.kernel(xs[0], 6)
    k += x.kernel(xs[1], 4)
    k *= 0.5
    del xs
    names, links, presence, counts = x.training(paired, n)
    train = [
        (
            {p for p, v in zip(names, a, strict=True) if v},
            Counter({t: int(v) for t, v in zip(links, b, strict=True) if v}),
        )
        for a, b in zip(presence, counts, strict=True)
    ]
    print("fit", n, flush=True)
    return regress(k, n, train)


def protocol(paired, features):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "draw": stage.DRAW,
        "proposals": model.protocol(paired),
        "source": x.protocol(paired, features),
        "weights": digest(Path(spatial.__file__)),
        "tower": spatial.TOWER,
        "cells": spatial.CELLS,
    }


def predict(new, old, fit, i):
    original = old["original"]
    pool = original + [new["graphs"][j] for j in new["extra"]["star"]]
    text = [compact(v) for v in pool]
    if len(set(text)) != len(text) or len(text) > graphs.BUDGET:
        raise ValueError("Bad pool")
    scores = np.array([score(obj, fit, i) for obj in pool]).T.tolist()
    shift = [score(obj, fit, (i + 1) % fit[1].shape[1])[2] for obj in pool]
    readout = {
        **dict(zip(TASKS, scores, strict=True)),
        "shift": shift,
        "original": scores[2][: len(original)],
    }
    ranks = {
        m: sorted(range(len(v)), key=lambda j, v=v: (-v[j], text[j]))
        for m, v in readout.items()
    }
    return {"scores": readout, "ranks": ranks}


def run(features, root, paired, tower, cells, published):
    private(root)
    a = graphs.verify(root / model.STUDY, stage.DRAW)
    b = graphs.verify(root / graphs.STUDY, model.prior.DRAW)
    if read(a[0] / "protocol.json") != model.protocol(paired) or read(
        b[0] / "protocol.json"
    ) != graphs.protocol(paired):
        raise ValueError("Wrong prediction bank")

    def case(i, trained):
        new, old = checked(*a, i), checked(*b, i)
        key = f"case_{i:03d}.json"
        if new["input"] != b[1][key]:
            raise ValueError("Wrong source")
        return {
            "rank": i,
            "input": [a[1][key], b[1][key]],
            **predict(new, old, trained, i - 1),
        }

    stamp = protocol(paired, features)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    if published:
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    else:
        case(1, fit(features, paired, tower, cells, 128))
        print("smoke done", flush=True)
    trained = fit(features, paired, tower, cells, 10000)
    if not published:
        record_json(out / "protocol.json", stamp)
    for part, ids in (("first", PILOT), ("all", range(1, 501))):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        saved = {}
        for i in ids:
            obj = json.loads(
                compact({**case(i, trained), "source": digest(out / "protocol.json")})
            )
            f = out / f"case_{i:03d}.json"
            if published or (part == "all" and i in PILOT):
                if read(f) != obj:
                    raise ValueError("Ranking drift")
            else:
                record_json(f, obj)
            saved[f.name] = digest(f)
        if not published:
            finish(out, part, saved)
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "tower", "cells"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
