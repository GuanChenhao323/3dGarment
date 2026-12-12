"""Preserve predicted seam passes on actual output representations, without reference access."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_boundary_lengths import dependencies, errors, failed, lengths
from compare_visible_repairs import pair
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from protected_projection import RADIUS, Problem, geometry
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_protected_projection import plans

from sewable.gen.stitch_program import compact
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges

STAGES = ("analytic", "metric", "mesh25", "mesh10")
BASE = ("equal_count", "median_count")
POLICIES = ("fixed", "scaled")


def ratios(sizes, op, mode):
    a, b = map(tuple, op[1:3])
    factor = op[3] if op[0] == "gather" else 1.0
    if mode == "fixed":
        return [(1 / factor, 1.0, 2.90)]
    if mode != "scaled":
        raise ValueError("Unknown policy")

    def scale(k, e):
        d = sizes["analytic"][e]
        return sizes[k][e] / d if d > 1e-8 else 1.0

    return [
        (scale(k, a) / factor, scale(k, b), 2.98 if k == "metric" else 2.99)
        for k in STAGES
    ]


def violations(sizes, ops):
    return {k: failed(errors(sizes[k], ops)) for k in STAGES}


def losses(bad):
    return {(k, i) for k in STAGES[1:] for i in bad[k] - bad["analytic"]}


def candidate(p, anchor, ops, sizes, missed, mode):
    model = Problem()
    shifts, dl = geometry(p, anchor, model)
    # Penalize the worst excess for each operation across deployment formats.
    # The original analytic pass remains a hard constraint even if slack is needed.
    for j, op in enumerate(ops):
        if j in missed:
            continue
        a, b = map(tuple, op[1:3])
        x, y = p.edge(a).length(), p.edge(b).length()
        factor = op[3] if op[0] == "gather" else 1.0
        offset = x / factor - y
        model.row([(dl[a], 1 / factor), (dl[b], -1)], -3 - offset, 3 - offset)
        slack = model.var(0, None, 1.0)
        for ca, cb, cap in ratios(sizes, op, mode):
            c = ca * x - cb * y
            for sign in (1, -1):
                model.row(
                    [(dl[a], sign * ca), (dl[b], -sign * cb), (slack, -1)],
                    hi=cap - sign * c,
                )
    sol = model.solve()
    if sol is None:
        return None
    panels = {}
    for name, panel in p.panels.items():
        panels[name] = {
            "shift": [
                sol[shifts[name, i]].tolist() for i in range(len(panel.vertices))
            ],
            "length": [
                float(sol[dl[name, i]]) if (name, i) in dl else None
                for i in range(len(panel.edges))
            ],
        }
    return {
        "solution": {"panels": panels, "radius": RADIUS, "turn": True},
        "factor": 1.0,
    }


def refine(p, anchor, ops, sizes, bad, mode):
    gaps = losses(bad)
    row = {"status": "stable", "step": None, "initial": len(gaps), "gained": 0}
    if not gaps:
        return row
    step = candidate(p, anchor, ops, sizes, bad["analytic"], mode)
    if step is None:
        return dict(row, status="limit")
    q = restore(p, **step)
    if _degenerate_edges(q, SolverConfig().min_edge_mm, p) or failures(q) - failures(
        anchor
    ):
        return dict(row, status="cut")
    measured = lengths(q)
    after = violations(measured, ops)
    if any(after[k] - bad[k] for k in STAGES):
        return dict(row, status="lost")
    gains = len({(k, i) for k, i in gaps if i not in after[k]})
    if not gains:
        return dict(row, status="unchanged")
    moved = max(
        float(np.abs(panel.vertices - anchor.panels[n].vertices).sum(1).max())
        for n, panel in q.panels.items()
    )
    return dict(
        row,
        status="changed",
        step=step,
        gained=gains,
        motion_um=round(1000 * moved),
        lengths={k: [[n, i, x] for (n, i), x in measured[k].items()] for k in STAGES},
    )


def solve(d, r, u, z, grid):
    if (
        len({v["rank"] for v in (d, r, u, z)}) != 1
        or len({v["status"] for v in (d, r, u, z)}) != 1
    ):
        raise ValueError("Wrong proposal")
    if d["status"] != "ok":
        return {}
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    eq = [["seam_equal", *k] for k in sorted(pair(t.a, t.b) for t in p.stitches)]
    med = plans(d["geometry"], r["program"], u["choices"], grid)[0]
    result = {}
    for m, ops in zip(BASE, (eq, med), strict=True):
        step = z["paths"][m]["step"]
        if not step:
            step = (
                u["paths"]["median"]["step"]
                if m == "median_count" and u["paths"]
                else z["equal_step"]
            )
        if m == "median_count" and not u["choices"]:
            if any(op[0] != "seam_equal" for op in med) or [
                pair(*op[1:3]) for op in eq
            ] != [pair(*op[1:3]) for op in med]:
                raise ValueError("Unexpected equal substitution")
            result[m] = result["equal_count"]
            continue
        anchor = restore(p, **step)
        sizes = lengths(anchor)
        bad = violations(sizes, ops)
        result[m] = {
            mode: refine(p, anchor, ops, sizes, bad, mode) for mode in POLICIES
        }
    return result


def run(pred, rules, draw, solved, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    p = read(pred / "sealed.json")
    r = read(rules / "sealed.json")
    u = read(draw / "protocol.json")
    lock = read(draw / "done.json")
    z = read(solved / "protocol.json")
    proof = read(solved / "done.json")
    if (
        p["files"]["draw.json"] != digest(pred / "draw.json")
        or r["source"] != digest(pred / "sealed.json")
        or r["rules"] != digest(rules / "rules.json")
        or u["source"] != digest(rules / "sealed.json")
        or lock["source"] != digest(draw / "protocol.json")
        or z["source"] != digest(draw / "done.json")
        or z["helpers"] != signature(z["helpers"])
        or proof["source"] != digest(solved / "protocol.json")
        or z["code"]
        != digest(Path(__file__).with_name("solve_protected_projection.py"))
    ):
        raise ValueError("Different controls")
    ds, rs = read(pred / "draw.json"), read(rules / "rules.json")
    if not len(ds) == len(rs) == len(proof["files"]) == 500:
        raise ValueError("Missing design")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(solved / "done.json"),
            "sampling": digest(Path(__file__).with_name("audit_boundary_lengths.py")),
            **dependencies(),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(8 if first else 500):
        name = f"case_{i + 1:03d}.json"
        path = out / name
        if (
            proof["files"][name] != digest(solved / name)
            or lock["files"][name] != digest(draw / name)
            or read(solved / name)["source"] != lock["files"][name]
            or ds[i]["rank"] != i + 1
        ):
            raise ValueError("Invalid case")
        if not path.exists():
            v = solve(ds[i], rs[i], read(draw / name), read(solved / name), u["grid"])
            record_json(
                path, json.loads(compact({"rank": i + 1, "source": stamp, "arms": v}))
            )
        row = read(path)
        if row["rank"] != i + 1 or row["source"] != stamp:
            raise ValueError("Incorrect resume")
        files[name] = digest(path)
        if (i + 1) % 25 == 0:
            print(i + 1, flush=True)
    record_json(
        out / ("first.json" if first else "done.json"),
        {"source": stamp, "files": files},
    )
    print("complete", len(files), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "rules", "draw", "solved", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
