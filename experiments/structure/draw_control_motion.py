"""Blind paired retries for sealed Joint drawings. No scoring references are read."""

import argparse
from pathlib import Path

from free_boundary_lengths import restore
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import draw_supervision as store
from experiments.structure import flexible_controls as solver
from experiments.structure import projection_barriers as bound
from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/flexible-control-motion.md")
STUDY = "control_motion_draw"
ARCHIVES = {
    "boundary_geometry": "c9ef49ca4d9d9843587039430f9128fdea83f981bd6e675f2099159a2cdd7c03"
}
ARMS = ("aligned", "mode", "equal")
METHODS = ("similarity", "flexible")


def blocked(p, ops):
    for op in ops:
        if solver.residual(p, op) <= 3:
            continue
        if (
            bound.floor_error(op, *(bound.relaxed(p.edge(tuple(e))) for e in op[1:3]))
            > 3 + bound.EPS
        ):
            return True
    return False


def solve(p, ops, solution):
    if solution["status"] != "ok":
        raise ValueError("Unexpected archive rejection")
    baseline = restore(p, **solution["step"])
    if all(solver.residual(baseline, op) <= 3 for op in ops):
        return {"status": "satisfied"}
    if blocked(p, ops):
        return {"status": "blocked"}
    allowed = failures(p) & failures(baseline)
    return {
        "status": "tried",
        **{k: solver.attempt(p, ops, k == "flexible", allowed) for k in METHODS},
    }


def process(row):
    obj = row["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    cache = {}
    out = {}
    for k in ARMS:
        c = row["rules"][k]
        sol = row["solutions"][k]
        label = compact([c, sol])
        if label not in cache:
            cache[label] = solve(p, expand(obj, c), sol)
        out[k] = cache[label]
    return {"trials": out}


def run(root, full, published):
    cfg = read(root / "boundary_geometry/protocol.json")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "modules": [
            digest(Path(m.__file__)) for m in (store, bound, solver, solver.turn)
        ],
        "archives": ARCHIVES,
        "paired": cfg["paired"],
        "helpers": signature(
            (
                "score_stitch_program",
                "free_boundary_lengths",
                "shared_lengths",
                "seam_reach",
                "guard_cut_geometry",
                "solve_local_seam_graph",
                "minimum_seam_radius",
            )
        ),
    }
    path = root / STUDY
    if not full:
        key = "boundary_geometry"
        index = store.old.bind(root / key, ARCHIVES[key])
        for i in range(1, 501):
            z = process(store.old.checked(root / key, index, i))
            if z["trials"]["aligned"]["status"] == "tried":
                probe = {"rank": i, "output": z, "input": index[f"case_{i:03d}.json"]}
                if not published:
                    path.mkdir(exist_ok=True)
                    record_json(path / "probe.json", probe)
                if probe != read(path / "probe.json"):
                    raise ValueError("Different pilot")
                break
    probe = read(path / "probe.json")
    tag["probe"] = digest(path / "probe.json")

    def draw(i, items, sig):
        z = process(items[0])
        if i == probe["rank"] and (
            sig["boundary_geometry"] != probe["input"] or z != probe["output"]
        ):
            raise ValueError("Trial drift")
        return z

    store.stage(root, STUDY, tag, full, published, draw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
