"""Apply the same length change to both readers' generated parent and pin it."""

import argparse
from pathlib import Path

import numpy as np
from audit_request_transfer import solution
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_contour_amounts import LOCK
from grade_symmetric_execution import PRED
from paired_program_peers import DEVELOPMENT, DRAW, archive
from predict_stitch_program import digest
from project_continued_roles import candidate
from project_stitch_addresses import answers
from scipy.optimize import brentq
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import vertices
from verify_continued_roles import CONT

from sewable.core.geometry import Arc
from sewable.gen.stitch_program import compact
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges

PLAN = Path("docs/locked-edge-response.md")
ARMS = ("program", "geometry")
READERS = ("hold", "equal", "ratio", "lookup", "model")
STEP = (-6.0, 6.0)
MIN = SolverConfig().min_edge_mm


def role(op):
    return op[0], None if op[0] == "seam_equal" else tuple(op[1])


def response(op, edited, x, y):
    if tuple(edited) not in (tuple(op[1]), tuple(op[2])):
        raise ValueError("Wrong edit")
    if op[0] == "seam_equal":
        return x
    donor = tuple(edited) == tuple(op[1])
    if op[0] == "gather":
        return x / op[3] if donor else x * op[3]
    if op[0] != "ease":
        raise ValueError("Unknown operation")
    f = 1 + op[3]
    lo, hi = (x / f, x) if donor else (x, x * f)
    return max(lo, min(y, hi))


def freeze(p):
    return {
        key
        for k, pan in p.panels.items()
        for i, e in enumerate(pan.edges)
        if isinstance(e, Arc)
        for key in vertices(p, (k, i))
    }


def slide(p, ref, target, fixed):
    # The non-endpoint control points stay in their original absolute positions.
    a, b = vertices(p, ref)
    pan = p.panels[a[0]]
    edge = p.edge(ref)
    old = edge.length()
    diff = target - old
    if abs(diff) < 1e-8:
        return "hit"
    ends = [(key[1], s) for key, s in ((a, -1.0), (b, 1.0)) if key not in fixed]
    u = pan.vertices[b[1]] - pan.vertices[a[1]]
    chord = float(np.linalg.norm(u))
    if not ends or chord < 1e-8:
        return "fixed"
    d = np.sign(diff) * u / chord
    limit = 10.0 / float(np.abs(d).sum())
    if diff < 0:
        limit = min(limit, (chord - 1e-6) / len(ends))
    if limit <= 0:
        return "short"
    base = {j: pan.vertices[j].copy() for j, _ in ends}

    def cost(t):
        for j, s in ends:
            pan.vertices[j] = base[j] + s * t * d
        pan.sync_edges()
        return edge.length() - target

    # Seek the first crossing. For shortening a curved edge its minimum
    # can precede the chord limit, so also sample interior steps.
    end = cost(limit)
    if end * diff < 0:
        grid = np.linspace(0, limit, 17)
        residuals = [cost(t) for t in grid]
        cross = next((i for i, y in enumerate(residuals) if y * diff >= 0), None)
        if cross is None:
            cost(grid[np.argmin(np.abs(residuals))])
            return "limited"
        limit = grid[cross]
    t = brentq(cost, 0.0, limit, xtol=1e-8)
    if abs(cost(t)) > 1e-5:
        raise ValueError("Inaccurate step")
    return "hit"


def delta(p, q, keys):
    rows = []
    for panel, index in sorted(keys):
        a = p.panels[panel].vertices[index]
        b = q.panels[panel].vertices[index]
        if not np.isfinite(b).all() or abs(a - b).sum() > 10.00001:
            raise ValueError("Movement outside budget")
        if not np.array_equal(a, b):
            rows.append([panel, index, b.tolist()])
    return rows


def edit(p, fixed, a, b, change, ops):
    x, y = (p.edge(ref).length() for ref in (a, b))
    q = p.copy()
    status = slide(q, a, x + change, fixed)
    if status != "hit" or _degenerate_edges(q, MIN, p):
        return {"status": status if status != "hit" else "degenerate"}
    pinned = set(vertices(p, a))
    if x <= 0:
        raise ValueError("Invalid initial edge")
    xnew = q.edge(a).length()
    partner = q.edge(b).length()
    targets = {
        "hold": partner,
        "equal": xnew,
        "ratio": y * xnew / x,
        **{k: response(op, a, xnew, partner) for k, op in ops.items()},
    }
    results = {}
    for k, t in targets.items():
        r = q.copy()
        s = slide(r, b, t, fixed | pinned)
        if abs(r.edge(a).length() - xnew) > 1e-6:
            raise ValueError("Pin moved")
        if _degenerate_edges(r, MIN, p):
            results[k] = {"status": "degenerate"}
        else:
            results[k] = {
                "status": s,
                "target": t,
                "moves": delta(p, r, pinned | set(vertices(p, b))),
            }
    return {"status": "hit", "results": results}


def generate(p, lookup, model):
    fixed = freeze(p)
    keys = sorted(pair(s.a, s.b) for s in p.stitches)
    if len(set(keys)) != len(keys) or any(
        [pair(*op[1:3]) for op in seq] != keys for seq in (model, lookup)
    ):
        raise ValueError("Wrong address set")
    trials = []
    for j, (u, v) in enumerate(zip(lookup, model, strict=True)):
        if role(u) == role(v):
            if u[3:] != v[3:]:
                raise ValueError("Reader-dependent estimator")
            continue
        ops = {"lookup": u, "model": v}
        entries = [
            edit(p, fixed, a, b, change, ops)
            for a, b in (keys[j], keys[j][::-1])
            for change in STEP
        ]
        trials.append({"index": j, "ops": ops, "edits": entries})
    return {"rejected": False, "n": len(keys), "trials": trials}


def run(val, draw, root, first, replay):
    cases, texts, seal = answers(val.parent / "paired", val, False)
    sources = [
        (draw, "project_stitch_addresses", DRAW),
        (root / "plans", "project_contour_amounts", LOCK),
        (root / "geometry_control", "project_geometry_amounts", PRED),
        (root / "continued_roles", "project_continued_roles", CONT),
    ]
    if seal != DEVELOPMENT or any(
        digest(p / "all/done.json") != h for p, k, h in sources
    ):
        raise ValueError("Different inputs")
    index = [inputs(p, "all", k) for p, k, _ in sources]
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "sources": [h for _, _, h in sources],
        "helpers": signature(
            (
                "audit_request_transfer",
                "project_continued_roles",
                "project_geometry_amounts",
                "project_stitch_addresses",
                "solve_local_seam_graph",
                "paired_program_peers",
                "score_stitch_program",
            )
        ),
        "engine": [
            digest(Path("sewable") / path)
            for path in ("core/geometry.py", "core/pattern.py", "solver/solve.py")
        ],
    }

    def one(i, name):
        d, j, g, c = [
            checked(p, idx, i)
            for (p, k, h), (_, idx) in zip(sources, index, strict=True)
        ]
        files = [idx[name] for _, idx in index]
        if not (
            d["design"] == cases[i - 1]["design_id"]
            and j["input"] == g["input"] == files[0]
            and c["input"][:2] == [files[0], files[2]]
        ):
            raise ValueError("Changed designs")
        record = {"input": files}
        for arm in ARMS:
            item = d["drawings"][arm]
            if "invalid" in item:
                record[arm] = {"rejected": True, "n": 0, "trials": []}
                continue
            if arm == "program":
                lookup, model = [
                    solution(item, j, k + "_contour") for k in ("procedure", "emitted")
                ]
            else:
                lookup = candidate(item, g)
                model = lookup if c["status"] == "same" else c["update"] or c["before"]
            p = parse_output(texts[arm][i - 1], arm)[0]
            record[arm] = generate(p, lookup["operations"], model["operations"])
        return record

    out = root / "locked_responses"
    if replay:
        s, idx = inputs(out, "all", Path(__file__).stem)
        if stamp != s:
            raise ValueError("Different code")
        rows = []
        for i in range(1, 501):
            row = checked(out, idx, i)
            new = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                **one(i, f"case_{i:03d}.json"),
            }
            if compact(new) != compact(row):
                raise ValueError("Different edit")
            rows.append(row)
    else:
        rows = archive(out, stamp, first, one)
    for arm in ARMS:
        print(
            arm,
            "rejected,disagreements",
            sum(r[arm]["rejected"] for r in rows),
            sum(len(r[arm]["trials"]) for r in rows),
        )
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "replay"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
