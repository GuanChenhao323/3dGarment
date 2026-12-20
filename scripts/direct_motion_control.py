"""Compare direct and staged displacement budgets on frozen repeat outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
from assignment_ease import (
    DIAGONALS,
    Line,
    SolverConfig,
    _degenerate_edges,
    as_trace,
    compact,
    contour_key,
    domain,
    expand,
    expected,
    failures,
    free_edges,
    initial,
    linprog,
    mapping_of,
    matrix,
    minimum_motion,
    pair,
    reference,
    residual,
    restore,
    slopes,
    structure,
    support,
    tolerance,
)
from grade_common_start import declarations
from grade_neutral_joint import displacement, geometry, program
from grade_panel_scales import (
    DRAW,
    POLICIES,
    SCORES,
    SEEDS,
    SIZES,
    archive,
    checked,
    cohort,
    digest,
    private,
    read,
    save,
    signature,
)

GRADES = "4e6f4df457e34a7eb6e211ab3726cd967f0861f277c9e2dadda6de5b8db582c5"
PLAN = Path("docs/panel-scale-controls.md")
RAW = {"status": "ok", "step": {"solution": {}, "factor": 0.0}}
FIELDS = (
    "full_rule",
    "verified",
    "joint",
    "t2",
    "stable_cut",
    "self_pass",
    "lost",
    "fixed",
    "harmed",
    "peak_um",
    "iou_ppm",
    "f1_ppm",
    "fallback",
)


# Keep frozen assignment_ease byte-identical. At budget=10, require identical steps.
def direct(p, ops, budget):
    mode = "reserve"
    # Same edge domains and displacement bounds as free_boundary_lengths.optimize.
    # The original solver is frozen for replay of earlier outputs.
    turn = True
    free = free_edges(p)
    vertices = {}
    edges = {}
    for name, panel in sorted(p.panels.items()):
        if not panel.is_loop():
            raise ValueError("Open contour")
        for i in range(len(panel.vertices)):
            vertices[name, i] = len(vertices)
        for i, edge in enumerate(panel.edges):
            edges[name, i] = edge
    if any(tuple(k) in free for op in ops for k in op[1:3]):
        raise ValueError("Free edge cannot carry a rule")
    # Split vertex motions into positive and negative parts along each Cartesian axis.
    n = 2 * len(vertices)
    limits = [(0.0, None)] * (2 * n)
    delta = {}
    for k, e in edges.items():
        if k not in free:
            delta[k] = len(limits)
            limits.append(domain(e))
    radius = len(limits)
    limits.append((0.0, None))
    rows = []
    rhs = []
    equations = []

    def limit(row, val=0.0):
        rows.append(row)
        rhs.append(val)

    def shift(i, axis, weight):
        j = 2 * i + axis
        return [(j, weight), (j + n, -weight)]

    for i in vertices.values():
        j = 2 * i
        limit([(j, 1.0), (j + 1, 1.0), (j + n, 1.0), (j + n + 1, 1.0), (radius, -1.0)])
    for k, e in edges.items():
        name, j = k
        a, b = [vertices[name, i] for i in p.panels[name].endpoints[j]]
        length = e.length()
        chord = e.pts[-1] - e.pts[0]
        if k in free:
            # The signed projection is a lower bound on the new straight edge length.
            row = []
            for axis, w in enumerate(chord / length):
                row.extend(shift(a, axis, w) + shift(b, axis, -w))
            limit(row, -domain(e)[0])
            continue
        col = delta[k]
        inv = 1.0 / length if length > 1e-7 else 0.0
        for axis in range(2):
            equations.append(
                shift(b, axis, 1.0) + shift(a, axis, -1.0) + [(col, -chord[axis] * inv)]
            )
        if isinstance(e, Line) or limits[col][1] == 0:
            continue
        for corner in support(e):
            for u, c in zip(DIAGONALS, corner, strict=True):
                r = shift(a, 0, u[0]) + shift(a, 1, u[1]) + [(col, c * inv)]
                for sign in (1.0, -1.0):
                    limit(
                        [(index, sign * value) for index, value in r] + [(radius, -1.0)]
                    )
    for op in ops:
        a, b = map(tuple, op[1:3])
        lo, hi = slopes(op)
        threshold = tolerance(op, mode)
        for x, y in ((lo, -1.0), (-hi, 1.0)):
            limit(
                [(delta[a], x), (delta[b], y)],
                threshold - x * edges[a].length() - y * edges[b].length(),
            )
    size = len(limits)
    cost = np.zeros(size)
    cost[radius] = 1.0
    problem = {
        "A_ub": matrix(rows, size),
        "b_ub": rhs,
        "A_eq": matrix(equations, size),
        "b_eq": np.zeros(len(equations)),
        "bounds": limits,
        "method": "highs-ds",
    }
    result = linprog(cost, **problem)
    if result.status == 2:
        return None, None
    if not result.success:
        raise RuntimeError(result.message)
    minimum = float(result.fun)
    if minimum > budget:
        return minimum, None
    limits[radius] = (0.0, min(budget, minimum + 0.00001))
    cost[radius] = 0.0
    cost[: 2 * n] = 1.0
    other = linprog(cost, **problem)
    if not other.success:
        raise RuntimeError(other.message)
    x = other.x
    move = (x[:n] - x[n : 2 * n]).reshape(-1, 2)
    panels = {}
    for name, panel in p.panels.items():
        panels[name] = {
            "shift": [
                move[vertices[name, i]].tolist() for i in range(len(panel.vertices))
            ],
            "length": [
                None if (name, i) in free else float(x[delta[name, i]])
                for i in range(len(panel.edges))
            ],
        }
    return minimum, {"turn": turn, "radius": float(x[radius]), "panels": panels}


def execute(p, ops, previous):
    r, solution = direct(p, ops, 20.0)
    if solution is None:
        return previous, "infeasible", r
    q = restore(p, solution)
    if any(residual(q, op) > tolerance(op, "reserve") + 1e-5 for op in ops):
        return previous, "tolerance", r
    if _degenerate_edges(q, SolverConfig().min_edge_mm, p) or failures(q) - failures(p):
        return previous, "cut", r
    return {"status": "ok", "step": {"solution": solution, "factor": 1.0}}, "", r


def compare(item, old, staged, ref):
    if not old["initial"]["complete"]:
        if staged["summary"]["complete"]:
            raise ValueError("A staged-only complete match requires grading")
        return None
    d = item["drawing"]
    obj = d["geometry"]
    truth = reference(ref)
    base, tr, p = initial(d, *truth, None)
    if not base["complete"] or not staged["summary"]["complete"]:
        raise ValueError("Initial complete")

    def order(ops):
        return sorted(ops, key=lambda op: pair(*op[1:3]))

    predicted = {k: order(expand(obj, item["rules"][k])) for k in POLICIES}
    native = {k: execute(p, ops, old["previous"][k]) for k, ops in predicted.items()}
    trace = as_trace(tr)
    ctx = mapping_of(p, ref, trace)
    exact = int(
        contour_key(*structure(obj))
        == contour_key(*structure(json.loads(ref["geometry_text"])))
    )
    issues = failures(p)

    def grade(sol, ops, limit):
        # Assess the final geometry relative to the ORIGINAL correspondence and issue set.
        # Restore verifies the LP bound including curve controls. Check actual motion separately.
        if sol["status"] != "ok":
            raise ValueError("Unexpected projection failure")
        q = restore(p, **sol["step"])
        movement = displacement(p, q)
        if (
            movement > limit + 1e-5
            or sol["step"]["solution"].get("radius", 0) > limit + 1e-5
        ):
            raise ValueError("Displacement")
        z, _, proof = geometry(q, ctx, trace, base, issues, RAW, exact)
        z["peak_um"] = round(movement * 1000)
        result = program(q, z, ops, expected(*truth), obj["stitches"], trace, exact)
        return result, proof

    declared = declarations(p, trace["oracle"])
    predicted["declared"] = declared
    native["declared"] = execute(p, declared, RAW)
    data = {}
    for k, ops in predicted.items():
        a = direct(p, ops, 10.0)
        if a != minimum_motion(p, ops, "reserve"):
            raise ValueError("Changed 10 mm optimizer")
        if k != "declared":
            prior = old["scores"][k]["reserve"]
            sol = old["solutions"][k]["reserve"]
            earlier = grade(sol, ops, 10.0)[0]
            if any(prior[f] != v for f, v in earlier.items()):
                raise ValueError("Changed reference grade")
        step, reason, r = native[k]
        z, proof = grade(step, ops, 20.0)
        if k == "declared" and not z["full_rule"]:
            raise ValueError("Reference transfer")
        data[k] = {
            "solution": step,
            "proof": proof,
            "reason": reason,
            "radius": r,
            "scores": {**z, "fallback": int(bool(reason))},
        }
    return {
        "nonplain": int(any(op[0] != "seam_equal" for op in declared)),
        "arms": data,
        "lookahead": staged["summary"]["original"],
        "unchanged": old["scores"]["original"]["reserve"],
    }


def totals(rows):
    data = []
    unique = []
    for arm in ("unchanged", "lookahead", *POLICIES, "declared"):

        def score(v, arm=arm):
            return v[arm] if arm in v else v["arms"][arm]["scores"]

        for kind in ("any", "nonplain", "plain"):

            def keep(x, kind=kind):
                return x and (kind == "any" or x["nonplain"] == int(kind == "nonplain"))

            for s in SEEDS:
                vals = [r["runs"][s] for r in rows if keep(r["runs"][s])]
                diff = [score(v)["joint"] - v["lookahead"]["joint"] for v in vals]
                data.append(
                    {
                        "type": kind,
                        "fit": s,
                        "arm": arm,
                        "complete": len(vals),
                        "within": sum(
                            (
                                v["arms"][arm]["radius"] is not None
                                and v["arms"][arm]["radius"] <= 20
                            )
                            for v in vals
                        )
                        if arm in (*POLICIES, "declared")
                        else "",
                        **{k: sum(score(v)[k] for v in vals) for k in FIELDS},
                        "gain_vs_staged": diff.count(1),
                        "loss_vs_staged": diff.count(-1),
                    }
                )
            group = [[v for v in r["runs"].values() if keep(v)] for r in rows]
            unique.append(
                {
                    "type": kind,
                    "arm": arm,
                    "n": len(rows),
                    "complete": sum(bool(g) for g in group),
                    **{
                        f: sum(any(score(v)[f] for v in g) for g in group)
                        for f in ("joint", "verified")
                    },
                }
            )
    return {"pdctrl_counts.csv": data, "pdctrl_unique.csv": unique}


def run(root, paired, refs, first, replay, published):
    private(root)
    files = []
    for folder, h in (
        ("assignment_repeat", DRAW),
        ("assignment_repeat_grade", SCORES),
        ("panel_scales", SIZES),
        ("panel_scales_grade", GRADES),
    ):
        path = root / folder
        table = read(path / "all.json")
        if (
            digest(path / "all.json") != h
            or digest(path / "protocol.json") != table["source"]
        ):
            raise ValueError("Source")
        files.append((path, table["files"]))
    m = read(files[0][0] / "protocol.json")
    if (
        digest(paired / "paired.json") != m["paired"]
        or digest(refs) != read(files[1][0] / "protocol.json")["refs"]
    ):
        raise ValueError("References")
    out = root / "direct_motion_control"
    stamp = {
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "grade": GRADES,
        "helpers": signature(
            (
                "grade_panel_scales",
                "grade_common_start",
                "grade_neutral_joint",
                "score_coupled_images",
                "assignment_ease",
                "grade_port_stream",
                "run_free_boundary",
                "free_boundary_lengths",
                "shared_lengths",
                "score_rule_recovery",
            )
        ),
    }
    truth = cohort(paired, refs)
    schedule = m["schedule"]

    def one(i):
        p, g, q, v = [checked(folder, idx, i) for folder, idx in files]
        if q["input"] != g["input"] or g["input"] != files[0][1][f"case_{i:03d}.json"]:
            raise ValueError("Drawing drift")
        data = {
            s: compare(
                p["runs"][s], g["runs"][s], v["runs"][s]["lookahead"], truth[i - 1]
            )
            for s in SEEDS
        }
        return {"runs": json.loads(compact(data))}

    if not published:
        archive(out, stamp, schedule, one, first, replay)
    if first:
        return
    idx = read(out / "all.json")
    if stamp != read(out / "protocol.json") or idx["source"] != digest(
        out / "protocol.json"
    ):
        raise ValueError("Drift")
    rows = [checked(out, idx["files"], i) for i in schedule]
    if len(rows) != 111 or [sum(bool(r["runs"][s]) for r in rows) for s in SEEDS] != [
        5,
        7,
    ]:
        raise ValueError("Lost designs")
    save(root / "assignment_grade/all", totals(rows), published)
    print(digest(out / "all.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("first", "replay", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
