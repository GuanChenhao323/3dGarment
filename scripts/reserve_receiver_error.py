"""Reserve a receiver-normalized tolerance on self-compliant projected drawings."""

import argparse
import itertools
from pathlib import Path

import numpy as np
from audit_request_transfer import solution
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_contour_amounts import LOCK
from guard_cut_geometry import failures, move
from paired_program_peers import DEVELOPMENT, DRAW, archive, locked
from predict_stitch_program import digest
from project_stitch_addresses import answers
from refine_generated_ease import impose
from scipy.optimize import linprog
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual, vertices

from sewable.core.geometry import Arc
from sewable.gen.stitch_program import compact
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges

SPEC = Path("docs/receiver-reserve.md")
POLICIES = ("emitted_contour", "procedure_contour", "emitted", "procedure")
MODES = ("tight", "reserve")


def limits(op, b0, mode):
    if mode not in MODES:
        raise ValueError("Invalid mode")
    if op[0] == "seam_equal":
        return [(1.0, -1.0, 3.0), (-1.0, 1.0, 3.0)]
    if op[0] not in ("ease", "gather") or b0 < 0:
        raise ValueError("Invalid request")
    ease = op[0] == "ease"
    p = op[3] + int(ease)
    if p < (1.0 if ease else 1.1):
        raise ValueError("Invalid ratio")
    rows = [(1 / p, -1.0, 0.99), (-1.0 if ease else -1 / p, 1.0, 0.99)]
    if mode == "reserve":
        radius = 3 / max(b0, 1e-12)
        rows.extend(
            [
                (min(1.0 if ease else 1 / 1.1, (1 + radius) / p), -1.0, 3.0),
                (-1.0 if ease else -max(0.0, 1 - radius) / p, 1.0, 3.0),
            ]
        )
    return rows


def lengths(q, op):
    return tuple(q.edge(tuple(a)).length() for a in op[1:3])


def excess(x, y, bounds):
    return max(0.0, max(u * x + v * y - b for u, v, b in bounds))


def step(origin, p, ops, rules, prior):
    fixed = {
        v
        for name, t in p.panels.items()
        for i, e in enumerate(t.edges)
        if isinstance(e, Arc)
        for v in vertices(p, (name, i))
    }
    active = sorted(
        {
            v
            for op, r in zip(ops, prior, strict=True)
            if op[0] != "seam_equal" and r > 1e-8
            for ref in op[1:3]
            for v in vertices(p, ref)
        }
        - fixed
    )
    if not active:
        return {}
    ix = {v: 2 * i for i, v in enumerate(active)}
    n = 2 * len(active)
    size = 2 * n + len(ops)
    rows = []
    rhs = []
    for (name, j), i in ix.items():
        start = p.panels[name].vertices[j] - origin.panels[name].vertices[j]
        for signs in itertools.product((-1, 1), repeat=2):
            row = np.zeros(size)
            row[i : i + 2] = signs
            row[n + i : n + i + 2] = -np.array(signs)
            rows.append(row)
            rhs.append(10.0 - np.dot(signs, start))
    for j, (op, bounds) in enumerate(zip(ops, rules, strict=True)):
        x, y = lengths(p, op)
        for h, (u, v, b) in enumerate(bounds):
            row = np.zeros(size)
            for ref, w in zip(op[1:3], (u, v), strict=True):
                g = p.edge(tuple(ref)).length_grad()
                for key, d in zip(vertices(p, ref), (g[0], g[-1]), strict=True):
                    if key in ix:
                        i = ix[key]
                        row[i : i + 2] += w * d
            row[n : 2 * n] = -row[:n]
            if h < 2:
                rows.append(row.copy())
                rhs.append(3.0 - u * x - v * y)
            row[2 * n + j] = -1.0
            rows.append(row)
            rhs.append(b - u * x - v * y)
    sol = linprog(
        np.r_[np.full(2 * n, 0.02), np.ones(len(ops))],
        A_ub=rows,
        b_ub=rhs,
        method="highs-ds",
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    delta = sol.x[:n] - sol.x[n : 2 * n]
    return {
        k: delta[i : i + 2]
        for k, i in ix.items()
        if np.linalg.norm(delta[i : i + 2]) > 1e-8
    }


def refine(origin, p, ops, mode):
    if not ops or any(residual(p, op) > 3 for op in ops):
        return None, "ineligible"
    rules = [limits(op, lengths(p, op)[1], mode) for op in ops]
    before = [excess(*lengths(p, op), r) for op, r in zip(ops, rules, strict=True)]
    if sum(before) < 1e-8:
        return None, "inside"
    delta = step(origin, p, ops, rules, before)
    if not delta:
        return None, "stationary"
    touched = {k[0] for k in delta}
    cut = failures(p, touched)
    for level in range(4):
        q = move(p, delta, [list(delta)], [level])
        if _degenerate_edges(q, SolverConfig().min_edge_mm, p) or any(
            residual(q, op) > 3 for op in ops
        ):
            continue
        after = sum(
            excess(*lengths(q, op), r) for op, r in zip(ops, rules, strict=True)
        )
        if not after + 1e-8 < sum(before) or failures(q, touched) - cut:
            continue
        motion = displacement(origin, q)
        if not motion <= 10.00001:
            raise ValueError("Cumulative budget")
        return {
            "operations": ops,
            "vertices": {k: v.vertices.tolist() for k, v in q.panels.items()},
            "motion": motion,
            "before": sum(before),
            "after": after,
            "scale": 2.0 ** (-level),
            "status": "ok",
        }, "changed"
    return None, "guard"


def propose(p, item, prev):
    variants = {}
    owners = {}
    notes = {}
    cache = {}
    for k in POLICIES:
        s = solution(item, prev, k)
        start = impose(p, s["vertices"])
        if abs(displacement(p, start) - s["motion"]) > 1e-7:
            raise ValueError("Changed projection")
        for mode in MODES:
            name = k + "_" + mode
            key = compact([s["operations"], s["vertices"], mode])
            if key not in cache:
                v, why = refine(p, start, s["operations"], mode)
                if v:
                    variants[name] = v
                cache[key] = (name if v else None, why)
            owners[name], notes[name] = cache[key]
    return {"solutions": variants, "owners": owners, "notes": notes}


def run(val, draw, root, first):
    locked(val / "graded.json", DEVELOPMENT)
    plans = root / "plans"
    _, df = inputs(draw, "all", "project_stitch_addresses")
    _, idx = inputs(plans, "all", "project_contour_amounts")
    if (
        digest(draw / "all/done.json") != DRAW
        or digest(plans / "all/done.json") != LOCK
    ):
        raise ValueError("Different archive")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(SPEC),
        "helpers": signature(
            (
                "audit_request_transfer",
                "project_contour_amounts",
                "solve_local_seam_graph",
                "refine_generated_ease",
                "paired_program_peers",
                "score_coupled_images",
                "guard_cut_geometry",
                "score_stitch_program",
                "project_stitch_addresses",
            )
        ),
        "draw": DRAW,
        "predictions": LOCK,
    }
    out = root / "reserve"
    cases, texts, _ = answers(val.parent / "paired", val, False)

    def evaluate(i, name):
        d = checked(draw, df, i)
        pred = checked(plans, idx, i)
        item = d["drawings"]["program"]
        if (
            d["design"] != cases[i - 1]["design_id"]
            or pred["input"] != df[name]
            or bool(pred["key"]) == ("invalid" in item)
        ):
            raise ValueError("Wrong source")
        z = {"input": [df[name], idx[name]], "rejected": int("invalid" in item)}
        if not z["rejected"]:
            p = parse_output(texts["program"][i - 1], "program")[0]
            z.update(propose(p, item, pred))
        return z

    rows = archive(out, stamp, first, evaluate)
    part = "first" if first else "all"
    print(
        sum(len(r.get("solutions", {})) for r in rows),
        "unique changes",
        digest(out / part / "done.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
