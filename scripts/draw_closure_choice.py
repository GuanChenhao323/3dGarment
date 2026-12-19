"""Select and seal closure states using transferred requests but no target coordinates."""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy
from closure_choice import BUDGET, GRID, TARGET, TOL, choose, path
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_curve_assignment import check_frozen
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_stitch_vertex import sealed
from guard_cut_geometry import failures
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from score_coupled_images import displacement
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges

SOURCES = {
    "orbit_draw": "draw_orbit_margin",
    "orbit_replay": "orbit_replay",
    "orbit_early_interval": "orbit_early",
}
ARMS = ("late", "early", "uniform", "local")


def parse(d):
    if d["status"] != "ok":
        raise ValueError("Invalid baseline")
    return parse_output(compact(d["geometry"]), "geometry")[0]


def mix(start, end, a):
    if a == 0:
        return start
    if a == 1:
        return end
    if not 0 < a < 1:
        raise ValueError("Interpolation")
    g = start["geometry"]
    panels = []
    for p, q in zip(g["panels"], end["geometry"]["panels"], strict=True):
        if p["name"] != q["name"]:
            raise ValueError("Changed panel order")
        u, v = np.asarray(p["verts"]), np.asarray(q["verts"])
        if u.shape != v.shape:
            raise ValueError("Vertex mismatch")
        panels.append({**p, "verts": ((1 - a) * u + a * v).tolist()})
    return {"status": "ok", "geometry": {**g, "panels": panels}}


def assemble(ds, selected):
    g = ds[0]["geometry"]
    panels = [
        ds[selected[p["name"]]]["geometry"]["panels"][i]
        for i, p in enumerate(g["panels"])
    ]
    return {"status": "ok", "geometry": {**g, "panels": panels}}


def measure(base, drawing, solution, ops):
    p = parse(drawing)
    q = restore(p, **solution["step"])
    shift = displacement(p, q)
    if shift > BUDGET + TOL:
        raise ValueError("Projection limit")
    return {
        **path(base, p, q),
        "projection": shift,
        "initial": displacement(base, p),
        "bad": sum(residual(q, op) > 3 for op in ops),
        "cut": int(bool(failures(q))),
        "start_cut": int(bool(failures(p))),
    }


def intervene(ds, ps, ops, cap, uniform, late):
    decision = choose(ps, ops, cap, uniform)
    if decision["status"] != "ok":
        return {**late, "status": decision["status"], "decision": decision}
    d = assemble(ds, decision["choice"])
    check_frozen(d, ds[0])
    step = {"status": "ok", "step": decision["step"]}
    stats = measure(ps[0], d, step, ops)
    p = parse(d)
    q = restore(p, **step["step"])
    if (
        stats["peak"] > cap + 2 * TOL
        or abs(stats["peak"] + stats["mean"] - decision["objective"]) > 5 * TOL
        or any(residual(q, o) > TARGET + TOL for o in ops)
    ):
        raise ValueError("Failed geometric reconstruction")
    old = failures(ps[0])
    status = "ok"
    for phase, shape in (("mid", p), ("final", q)):
        if _degenerate_edges(shape, SolverConfig().min_edge_mm, ps[0]):
            status = phase + "_degenerate"
            break
        if failures(shape) - old:
            status = phase + "_cut"
            break
    proposal = {"drawing": d, "solution": step, "stats": stats}
    if status != "ok":
        return {**late, "status": status, "decision": decision, "rejected": proposal}
    return {**proposal, "status": "ok", "decision": decision}


def draw(start, end, rules, late_step, early_step):
    check_frozen(end, start)
    base = parse(start)
    ops = expand(start["geometry"], rules)
    result = {}
    for m, d, step in (("late", start, late_step), ("early", end, early_step)):
        result[m] = {
            "status": "baseline",
            "drawing": d,
            "solution": step,
            "stats": measure(base, d, step, ops),
        }
    cap = result["early"]["stats"]["peak"]
    ds = [mix(start, end, t) for t in GRID]
    try:
        ps = [parse(d) for d in ds]
    except ERRORS as e:
        for m in ARMS[2:]:
            result[m] = {
                **result["late"],
                "status": "interpolation_rejected",
                "reason": str(e),
            }
        return result
    for m in ARMS[2:]:
        result[m] = intervene(ds, ps, ops, cap, m == "uniform", result["late"])
    a, b = [result[m].get("decision", {}) for m in ARMS[2:]]
    if a.get("status") == "ok" and (
        b.get("status") == "infeasible"
        or b.get("objective", 0) > a["objective"] + 5 * TOL
    ):
        raise ValueError("Local excludes common assignment")
    return result


def load_records(root):
    meta, files = {}, {}
    for k, v in SOURCES.items():
        meta[k], files[k] = inputs(root / k, "all", v)
    selected = meta["orbit_replay"]["chosen"]
    if len(selected) != 14 or len(set(selected)) != 14:
        raise ValueError("Selected cases")
    return files, selected


def run(root, first, published):
    private(root)
    files, selected = load_records(root)
    folder = root / "choice_draw"
    info = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/closure-choice.md")),
        "helpers": signature(
            (
                *SOURCES.values(),
                "closure_choice",
                "shared_lengths",
                "free_boundary_lengths",
                "minimum_seam_radius",
                "score_stitch_program",
                "guard_cut_geometry",
                "score_coupled_images",
            )
        ),
        "sources": {k: digest(root / k / "all/done.json") for k in SOURCES},
        "grid": list(GRID),
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "chosen": selected,
    }
    if published:
        meta, archive = inputs(folder, "all", "draw_closure_choice")
        if meta != info:
            raise ValueError("Run drift")
    else:
        folder.mkdir(exist_ok=True)
        record_json(folder / "protocol.json", info)
    h = digest(folder / "protocol.json")
    pilot = None if first else sealed(folder, "first")
    saved = {}
    for rank, i in enumerate(selected[:2] if first else selected, 1):
        f = f"case_{i:03d}.json"
        sig = {k: ff[f] for k, ff in files.items()}
        old, late, early = [checked(root / k, files[k], i) for k in SOURCES]
        if late["input"][1] != sig["orbit_draw"] or any(
            early["input"][k] != sig[k] for k in ("orbit_draw", "orbit_replay")
        ):
            raise ValueError("Pairing drift")
        rules = late["methods"]["all"]["rules"]
        arms = draw(
            old["outputs"]["adaptive"]["closed"]["drawing"],
            early["generated"]["closed"]["drawing"],
            rules,
            late["methods"]["all"]["solution"],
            early["solution"],
        )
        row = json.loads(
            compact(
                {"rank": i, "source": h, "input": sig, "rules": rules, "arms": arms}
            )
        )
        if pilot and i in selected[:2] and checked(folder, pilot, i) != row:
            raise ValueError("Pilot drift")
        if published:
            if checked(folder, archive, i) != row:
                raise ValueError("Generation replay drift")
        else:
            record_json(folder / f, row)
        saved[f] = digest(folder / f)
        print(rank, *[arms[m]["status"] for m in ARMS[2:]], flush=True)
    part = "first" if first else "all"
    if not published:
        finish(folder, part, saved)
    if sealed(folder, part) != saved:
        raise ValueError("Unsealed drawings")
    print(digest(folder / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
