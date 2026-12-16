"""Test whether any edited training drawing can supply the actual seam endpoints.

Privileged diagnosis only. Maximize over drawings and one-to-one seam assignment.
Relax shared panel identity and orientation, so every valid retrieval is included.
"""

import argparse
from itertools import permutations, product
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from decode_jacket_headers import folder, panel_cases
from direct_gather_mode import finish
from draw_port_stream import checked
from external_8b_capacity import GRADES, archived, population
from grade_external_8b import truth
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.core.pattern import Pattern
from sewable.eval.metrics import panel_outline, polygon_centroid


def describe(p):
    if len(p.panels) != 3 or len(p.stitches) != 4:
        raise ValueError("Wrong family")
    rings = {k: panel_outline(q) for k, q in p.panels.items()}
    centers = {k: polygon_centroid(x) for k, x in rings.items()}
    widths = {k: np.ptp(x, axis=0) for k, x in rings.items()}
    tips = []
    sizes = []
    for s in p.stitches:
        tips.append(
            [
                np.stack([p.edge(a).start, p.edge(a).end]) - centers[a[0]]
                for a in (s.a, s.b)
            ]
        )
        sizes.append([widths[a[0]] for a in (s.a, s.b)])
    return (
        np.stack(tips),
        np.stack(sizes),
        sum(abs(v.area()) for v in p.panels.values()),
    )


def stack(items):
    return tuple(np.stack(rows) for rows in zip(*items, strict=True))


def costs(bank, ref):
    tips, sizes, areas = bank
    target, extent, area = ref
    scale = np.sqrt(area / areas)[:, None, None, None, None, None, None]
    # Axes are source design, source seam, reference seam, source side,
    # reference side, endpoint, coordinate. Each side can choose its own symmetry.
    goal = target[None, None, :, None]
    shape = (len(tips), 4, 4, 2, 2)
    out = {k: np.full(shape, np.inf) for k in ("native", "symmetric", "area", "box")}
    for swapped in (False, True):
        src = tips[..., ::-1] if swapped else tips
        span = sizes[..., ::-1] if swapped else sizes
        box = (
            extent[None, None, :, None, :, None, :] / span[:, :, None, :, None, None, :]
        )
        for x, y in product((1, -1), repeat=2):
            u = src[:, :, None, :, None] * np.array([x, y])
            for k, s in (("symmetric", 1.0), ("area", scale), ("box", box)):
                loc = u * s
                err = np.minimum(
                    *[
                        np.linalg.norm(loc - z, axis=-1).max(axis=-1)
                        for z in (goal, goal[..., ::-1, :])
                    ]
                )
                if not swapped and x == y == 1 and k == "symmetric":
                    out["native"] = err.copy()
                np.minimum(out[k], err, out=out[k])
    return {
        k: np.minimum(
            np.maximum(v[..., 0, 0], v[..., 1, 1]),
            np.maximum(v[..., 0, 1], v[..., 1, 0]),
        )
        for k, v in out.items()
    }


def support(d):
    if d.shape[1:] != (4, 4) or not np.all(np.isfinite(d)):
        raise ValueError("Invalid cost tensor")
    perms = np.array(list(permutations(range(4))))
    options = d[:, np.arange(4), perms]
    # All four hits must come from one drawing, with no repeated seam.
    results = {}
    for radius in (10, 20, 50):
        per_design = (options <= radius).sum(axis=2).max(axis=1)
        results[str(radius)] = {
            "best": int(per_design.max()),
            "any_hit": int(per_design.max() > 0),
            "complete": int(per_design.max() == 4),
            "candidates": int((per_design > 0).sum()),
        }
    return results


def load_bank(d):
    src = d / "surgery"
    _, files = inputs(src, "all", "measure_panel_surgery")
    items = []
    order = []
    for i in range(1, 656):
        r = checked(src, files, i)
        for j, a in enumerate(r["trials"]):
            if r["clean"] and a["state"] == "ok" and a["directed"]:
                items.append(describe(Pattern.from_json(a["drawing"])))
                order.append([i, j])
    if len(items) != 191 or len({i for i, j in order}) != 101:
        raise ValueError("Incomplete training source")
    return stack(items), order


def summarize(rows):
    scores = []
    for k in rows[0]["scores"]:
        for t in (10, 20, 50):
            group = [r["scores"][k][str(t)] for r in rows]
            scores.append(
                dict(
                    support="all",
                    method=k,
                    radius=t,
                    n=len(rows),
                    joins=4 * len(rows),
                    drawings=191,
                    identity=4 * len(rows),
                    **{f: sum(x[f] for x in group) for f in group[0]},
                )
            )
    return {"scores.csv": scores}


def run(root, pred, grade, first):
    d = folder(root)
    m, prior = inputs(d / "span_scale", "all", "audit_span_scale")
    if m["references"] != GRADES or m["previous"] != digest(
        d / "span_bound/all/done.json"
    ):
        raise ValueError("Wrong reference")
    cases = panel_cases(read(root / "inputs.json"))
    external, pf = population(pred)
    _, tf = archived(grade, GRADES)
    bank, order = load_bank(d)
    out = d / "span_library"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "previous": digest(d / "span_scale/all/done.json"),
            "surgery": digest(d / "surgery/all/done.json"),
            "order": order,
            "references": GRADES,
            "helpers": signature(
                (
                    "audit_span_scale",
                    "measure_panel_surgery",
                    "grade_external_8b",
                    "decode_jacket_headers",
                )
            ),
            "modules": {
                k: digest(Path("sewable", k + ".py"))
                for k in ("core/pattern", "core/geometry", "eval/metrics")
            },
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "bound_edited_library")[1]
    rows = []
    saved = {}
    for j, c in enumerate(cases[: 2 if first else 16], 1):
        i = c["rank"]
        ref = describe(truth(external[i - 1], pf, grade, tf, i))
        if checked(d / "span_scale", prior, j)["external"] != i:
            raise ValueError("Wrong roster")
        if any(np.diag(v[0]).max() > 1e-6 for v in costs(stack([ref]), ref).values()):
            raise ValueError("Identity drift")
        err = costs(bank, ref)
        row = {
            "source": h,
            "rank": j,
            "external": i,
            "scores": {k: support(v) for k, v in err.items()},
            "errors": {k: v.tolist() for k, v in err.items()},
        }
        name = f"case_{j:03d}.json"
        if pilot and j <= 2 and checked(out, pilot, j) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", saved, summarize(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "pred", "grade"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
