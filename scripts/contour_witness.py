"""Select an existing drawing using predicted panel geometry and stitch multiplicity."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from paired_endpoint import DEVELOPMENT
from panel_identity import DRAWINGS, LOCK, descriptor
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from select_by_draft import ARMS, predictions

from sewable.eval.metrics import panel_outline
from sewable.gen.stitch_program import compact

PLAN = Path("docs/panel-vote.md")


def describe(p):
    ids = {k: i for i, k in enumerate(p.panels)}
    coords = np.stack([descriptor(panel_outline(x)) for x in p.panels.values()])
    joins = Counter(tuple(sorted((ids[s.a[0]], ids[s.b[0]]))) for s in p.stitches)
    return coords, joins


def witness(text, arm):
    try:
        p = parse_output(text, arm)[0]
    except ERRORS:
        return None
    return describe(p)


def permute(v):
    by_count = defaultdict(list)
    for i, r in enumerate(v):
        if r is not None:
            by_count[len(r[0])].append(i)
    nxt = [None] * len(v)
    for ids in by_count.values():
        if len(ids) > 1:
            for a, b in zip(ids, ids[1:] + ids[:1], strict=True):
                nxt[a] = b
    return nxt


def score(proposal, other):
    if other is None:
        return 0, 0.0
    x, edges = proposal
    y, target = other
    d = cdist(x, y)
    r, c = linear_sum_assignment(d)
    assigned = dict(zip(r.tolist(), c.tolist(), strict=True))
    matched = Counter()
    for (a, b), n in edges.items():
        if a in assigned and b in assigned:
            matched[tuple(sorted((assigned[a], assigned[b])))] += n
    return sum((matched & target).values()), float(d[r, c].sum())


def compare(opts, other):
    (am, ad), (bm, bd) = [score(p, other) for p in opts]
    return {"votes": am - bm, "distance": bd - ad}


def predict(witnesses, shift, j, opts):
    if opts[0][1] != opts[1][1] or len(opts[0][0]) != len(opts[1][0]):
        raise ValueError("Different predicted structure")
    cur = {}
    nxt = {}
    for k, v in witnesses.items():
        i = shift[k][j]
        cur[k] = compare(opts, v[j])
        nxt[k] = compare(opts, v[i] if i is not None else None)
    margins = {k: v["votes"] for k, v in cur.items()}
    margins.update(
        {
            "both": sum(margins.values()),
            "wrong": sum(v["votes"] for v in nxt.values()),
            "distance": sum(v["distance"] for v in cur.values()),
        }
    )
    return {
        "valid": {k: int(v[j] is not None) for k, v in witnesses.items()},
        "shift": {k: v[j] for k, v in shift.items()},
        "original": cur,
        "wrong": nxt,
        "margins": margins,
    }


def run(root, validation, paired, first):
    private(root)
    src = {k: inputs(root / k, "all", v) for k, v in DRAWINGS.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    info, text = predictions(validation)
    if (
        h != LOCK
        or info["source"] != read(paired / "paired.json")["val"]["geometry"]["sha256"]
        or digest(paired / "paired.json") != src["contour_covariance"][0]["paired"]
    ):
        raise ValueError("Changed split")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "helpers": {
            **src["stronger"][0]["helpers"],
            **signature(
                (
                    *DRAWINGS.values(),
                    "panel_identity",
                    "select_by_draft",
                    "paired_endpoint",
                    "predict_stitch_program",
                )
            ),
        },
        "sources": h,
        "validation": DEVELOPMENT,
        "metrics": digest(Path("sewable/eval/metrics.py")),
    }
    witnesses = {k: [witness(x, k) for x in text[k]] for k in ARMS}
    shift = {k: permute(v) for k, v in witnesses.items()}
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        c, b = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if b["input"]["contour_covariance"] != sig["contour_covariance"]:
            raise ValueError("Unlinked proposals")
        d1, d2 = c["drawings"]["no_ease"]["geometry"], b["drawing"]["geometry"]
        if d1["stitches"] != d2["stitches"]:
            raise ValueError("Changed stitches")
        opts = [describe(parse_output(compact(d), "geometry")[0]) for d in (d1, d2)]
        rows.append({"rank": i, "input": sig, **predict(witnesses, shift, i - 1, opts)})
    seal(root / "contour_witness", meta, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "validation", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
