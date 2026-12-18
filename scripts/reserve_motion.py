"""Allocate predicted panel motion before applying the standard last projection."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_role_pool import METHODS
from free_boundary_lengths import optimize, restore
from guard_cut_geometry import failures
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from run_free_boundary import attempt
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from shared_lengths import DIAGONALS, support
from solve_local_seam_graph import residual

from sewable.core.geometry import Line
from sewable.gen.stitch_program import compact, expand
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges

SPEC = Path("docs/reserve-motion.md")
HOST = "ad97c03ac662bc126c1517124ecef5c226bc700b04fe3bcd5e4724c8adf464e2"
POLICIES = tuple(m for m in METHODS if m != "raw")
BRANCHES = ("direct", "staged")
REASONS = ("satisfied", "error", "intermediate", "safety", "residual", "accepted")


def split_panel(panel, data):
    moves = np.asarray(data["shift"], dtype=float)
    peak = float(np.abs(moves).sum(1).max())
    for (a, _), edge, dl in zip(
        panel.endpoints, panel.edges, data["length"], strict=True
    ):
        if dl and not isinstance(edge, Line):
            w = moves[a] @ DIAGONALS.T + (dl / edge.length()) * support(edge)
            peak = max(peak, float(np.abs(w).max()))
    if not 0 <= peak <= 30.00001:
        raise ValueError("Excess trial motion")
    fraction = 0.0 if peak <= 10.0 else min(20.0, peak - 10.0) / peak
    return {
        "shift": (fraction * moves).tolist(),
        "length": [None if x is None else x * fraction for x in data["length"]],
    }, peak


def first_step(p, trial):
    panels = {}
    pressure = {}
    for k, v in trial["panels"].items():
        panels[k], pressure[k] = split_panel(p.panels[k], v)
    early = {"turn": True, "radius": 20.0, "panels": panels}
    return early, pressure


def safe(p, q, issues):
    return not (
        _degenerate_edges(q, SolverConfig().min_edge_mm, p) or failures(q) - issues
    )


def inspect(p, q, ops, issues, limit):
    shift = displacement(p, q)
    if shift > limit + 1e-5:
        raise ValueError("Excess motion")
    if not safe(p, q, issues):
        return "safety"
    if any(residual(q, o) > 3 for o in ops):
        return "residual"
    return "accepted"


def predict(p, ops, previous, issues):
    if previous["status"] != "ok":
        raise ValueError("Expected original solution")
    old = restore(p, **previous["step"])
    bad = sum(residual(old, o) > 3 for o in ops)
    out = {"bad": bad, "direct": "satisfied", "staged": "satisfied"}
    if not bad:
        return out
    interior = any(o[0] != "seam_equal" for o in ops)
    try:
        trial = optimize(p, ops, turn=True, interior=interior, budget=30.0)
    except (RuntimeError, ArithmeticError, np.linalg.LinAlgError) as e:
        return {"bad": bad, "direct": "error", "staged": "error", "error": str(e)}
    q = restore(p, trial)
    out["trial"] = trial
    out["direct"] = inspect(p, q, ops, issues, 30.0)
    early, pressure = first_step(p, trial)
    out["pressure"] = pressure
    base = restore(p, early)
    if displacement(p, base) > 20.00001 or displacement(base, q) > 10.00002:
        raise ValueError("Invalid displacement split")
    if not safe(p, base, issues):
        out["staged"] = "intermediate"
        return out
    late = attempt(base, ops, True, interior)
    out["late"] = late
    if late["status"] != "ok":
        out["staged"] = "error"
        return out
    final = restore(base, **late["step"])
    if displacement(base, final) > 10.00001:
        raise ValueError("Final projection exceeded 10 mm")
    out["staged"] = inspect(p, final, ops, issues, 30.0)
    return out


def generate(d):
    if d["drawing"]["status"] != "ok" or set(d["rules"]) | set(d["missing"]) != set(
        POLICIES
    ):
        raise ValueError("Wrong drawing")
    obj = d["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    issues = failures(p)
    cache = {}
    trials = {}
    owners = {}
    for k in POLICIES:
        if k in d["missing"]:
            continue
        codes = d["rules"][k]
        key = compact(codes)
        if key not in cache:
            ops = sorted(expand(obj, codes), key=lambda o: pair(*o[1:3]))
            if not any(codes):
                ops = [["seam_equal", *pair(*o[1:3])] for o in ops]
            trials[k] = predict(p, ops, d["solutions"][k], issues)
            cache[key] = k
        elif d["solutions"][cache[key]] != d["solutions"][k]:
            raise ValueError("Conflicting baseline")
        owners[k] = cache[key]
    return {"trials": trials, "owners": owners}


def run(root, first, replay):
    private(root)
    a = root / "role_outlines"
    out = root / "motion_trials"
    m, f = inputs(a, "all", "draw_role_pool")
    if digest(a / "all/done.json") != HOST:
        raise ValueError("Wrong input")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "spec": digest(SPEC),
        "host": HOST,
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "draw_role_pool",
                    "free_boundary_lengths",
                    "shared_lengths",
                    "run_free_boundary",
                    "guard_cut_geometry",
                    "score_coupled_images",
                    "solve_local_seam_graph",
                    "score_stitch_program",
                )
            ),
        },
    }
    if replay:
        old, saved = inputs(out, "all", Path(__file__).stem)
        if old != meta:
            raise ValueError("Changed protocol")
    else:
        saved = {}
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        row = json.loads(
            compact(
                dict(
                    rank=i,
                    input=f[name],
                    source=digest(out / "protocol.json"),
                    **generate(checked(a, f, i)),
                )
            )
        )
        if (replay and row != checked(out, saved, i)) or (
            pilot and i in PILOT and row != checked(out, pilot, i)
        ):
            raise ValueError("Replay mismatch")
        if not replay:
            record_json(out / name, row)
            saved[name] = digest(out / name)
        if i % 100 == 0:
            print(i, flush=True)
    part = "first" if first else "all"
    if not replay:
        finish(out, part, saved)
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
