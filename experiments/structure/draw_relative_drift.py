"""Seal paired blind projections on the fixed Height geometry and stitches."""

import argparse
from pathlib import Path

from free_boundary_lengths import restore
from guard_cut_geometry import failures
from predict_stitch_program import digest
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from experiments.structure import draw_supervision as draw
from experiments.structure import independent_controls
from experiments.structure import relative_drift as solver
from experiments.structure.draw_height_curves import ARCHIVE, RULES, policy
from sewable.gen.stitch_program import compact, expand

STUDY = "draw_relative_drift"
SPEC = Path("docs/relative-drift.md")
METHODS = solver.METHODS


def attempt(p, ops, saved, issues):
    if saved["status"] != "ok":
        return {"status": "failed"}
    q = restore(p, **saved["step"])
    if all(residual(q, o) <= 3 for o in ops):
        return {"status": "satisfied"}
    allowed = issues & failures(q)
    model = solver.form(p, ops)
    return {
        "status": "tried",
        **{k: solver.solve(p, ops, model, k, allowed) for k in METHODS},
    }


def generate(i, items, sig):
    owner = items[0]["owners"]["height"]
    entry = items[0]["entries"].get(owner)
    if not entry or entry["drawing"]["status"] != "ok":
        return {"trials": {k: {"status": "missing"} for k in RULES}}
    obj = entry["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    issues = failures(p)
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
        "policies": digest(Path(__file__).with_name("draw_height_curves.py")),
        "modules": [
            digest(Path(m.__file__)) for m in (solver, draw, independent_controls)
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
