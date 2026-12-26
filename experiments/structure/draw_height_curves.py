"""Retry generated requests within one raw 10 mm movement budget."""

import argparse
from pathlib import Path

from free_boundary_lengths import restore
from predict_stitch_program import digest
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import draw_supervision as draw
from experiments.structure import independent_controls as solver
from experiments.structure import projection_barriers as bounds
from experiments.structure import turning_seams
from sewable.gen.stitch_program import compact, expand

STUDY = "height_curve_trials"
SPEC = Path("docs/height-curve-motion.md")
ARCHIVE = "b78431e620a1f460d239ab21b70d7a18a8ac986b700f94e964c993071b839fd9"
RULES = ("predicted", "mode", "equal")
METHODS = ("turn", "flex")


def policy(k):
    return "equal" if k == "equal" else "height_" + k


def attempt(p, ops, saved, issues):
    if saved["status"] != "ok":
        return {"status": "failed"}
    q = restore(p, **saved["step"])
    if all(solver.residual(q, o) <= 3 for o in ops):
        return {"status": "satisfied"}
    for o in ops:
        pair = [p.edge(tuple(t)) for t in o[1:3]]
        if (
            bounds.floor_error(o, *(bounds.individual(e, 10.0)[1] for e in pair))
            > 3 + bounds.EPS
            and bounds.floor_error(o, *(bounds.relaxed(e) for e in pair))
            > 3 + bounds.EPS
        ):
            return {"status": "blocked"}
    allowed = issues & solver.failures(q)
    return {
        "status": "tried",
        **{k: solver.candidate(p, ops, k == "flex", allowed) for k in METHODS},
    }


def generate(i, items, sig):
    owner = items[0]["owners"]["height"]
    entry = items[0]["entries"].get(owner)
    if not entry or entry["drawing"]["status"] != "ok":
        return {"trials": {k: {"status": "missing"} for k in RULES}}
    obj = entry["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    issues = solver.failures(p)
    cache = {}
    output = {}
    for k in RULES:
        name = policy(k)
        ops = sorted(expand(obj, entry["rules"][name]), key=lambda op: sorted(op[1:3]))
        saved = entry["solutions"][name]
        key = compact([ops, saved])
        if key not in cache:
            cache[key] = attempt(p, ops, saved, issues)
        output[k] = cache[key]
    return {"trials": output}


def run(root, full, published):
    tag = {
        "archives": {"draw_height_programs": ARCHIVE},
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "modules": [
            digest(Path(m.__file__)) for m in (solver, draw, bounds, turning_seams)
        ],
        "helpers": signature(
            (
                "shared_lengths",
                "seam_reach",
                "free_boundary_lengths",
                "guard_cut_geometry",
                "minimum_seam_radius",
                "score_stitch_program",
                "solve_local_seam_graph",
            )
        ),
    }
    draw.stage(root, STUDY, tag, full, published, generate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
