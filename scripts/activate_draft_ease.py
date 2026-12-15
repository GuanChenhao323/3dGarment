"""Exercise the upper limit of a predicted ease interval on frozen free drawings."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_coupled_images import displacement
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from select_by_draft import predictions
from solve_local_seam_graph import solve_local

from sewable.gen.stitch_program import compact

POLICIES = ("reader", "mixed", "procedure")
MODES = ("parent", "repeat", *POLICIES)


def restore(p, step):
    q = p.copy()
    if set(step["vertices"]) != set(q.panels):
        raise ValueError("Changed roster")
    for k, v in q.panels.items():
        v.vertices[:] = step["vertices"][k]
        v.sync_edges()
    delta = displacement(p, q)
    if not delta <= 10.00001 or abs(delta - step["motion"]) > 1e-7:
        raise ValueError("Changed edit displacement")
    return q


def target(programs):
    def keys(ops):
        return [pair(*o[1:3]) for o in ops]

    ids = keys(programs["mixed"])
    if ids != sorted(set(ids)) or any(keys(programs[k]) != ids for k in POLICIES):
        raise ValueError("Different addresses")
    return next(
        (
            i
            for i in range(len(ids))
            if any(programs[k][i][0] == "ease" for k in POLICIES)
        ),
        None,
    )


def requested(programs, j, m):
    ops = list(programs["mixed"])
    if m in POLICIES:
        op = programs[m][j]
        if op[0] != "ease":
            return None
        ops[j] = op
    return ops


def equation(ops, j):
    op = ops[j]
    if op[0] != "ease" or not 0 <= op[3] <= 0.5:
        raise ValueError("Expected ease")
    # The LP computes |D/r-R| using the ratio branch. This temporary
    # equation never enters the persistent operation list or the exporter.
    result = list(ops)
    result[j] = ["gather", op[1], op[2], 1 + op[3]]
    return result


def prepare(text, d):
    try:
        raw = parse_output(text, "geometry")[0]
    except ERRORS as exc:
        if d != {"invalid": str(exc)}:
            raise ValueError("Rejection changed") from exc
        return "rejected", None
    step = d["variants"]["mixed"]
    if step["status"] != "ok":
        return "invalid_parent", None
    q = restore(raw, step)
    programs = {k: d["variants"][k]["operations"] for k in POLICIES}
    j = target(programs)
    if j is None:
        return "no_ease", None
    if [pair(*o[1:3]) for o in programs["mixed"]] != sorted(
        pair(s.a, s.b) for s in raw.stitches
    ):
        raise ValueError("Different graph")
    return "selected", (raw, q, programs, j)


def execute(parent, programs, j):
    steps = {}
    memo = {}
    for m in MODES[1:]:
        actions = requested(programs, j, m)
        if actions is None:
            steps[m] = {"status": "abstain"}
            continue
        objective = actions if m == "repeat" else equation(actions, j)
        token = compact(objective)
        if token not in memo:
            try:
                q = solve_local(parent, objective)
            except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
                memo[token] = {"status": "failed", "reason": str(exc)}
            else:
                motion = displacement(parent, q)
                if not motion <= 10.00001:
                    raise ValueError("Edit exceeds motion budget")
                memo[token] = {
                    "status": "ok",
                    "motion": motion,
                    "vertices": {k: v.vertices.tolist() for k, v in q.panels.items()},
                }
        steps[m] = memo[token]
    return steps


def run(validation, head, first):
    part = "first" if first else "all"
    out = head / "edit"
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Home only")
    _, pf = inputs(head / "project", "all", "solve_draft_amounts")
    _, text = predictions(validation)
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "project": digest(head / "project/all/done.json"),
            "helpers": signature(
                (
                    "solve_draft_amounts",
                    "select_by_draft",
                    "score_coupled_images",
                    "score_stitch_program",
                    "solve_local_seam_graph",
                    "compare_visible_repairs",
                    "repair_rectangular_panels",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    files = {}
    pilot = None if first else inputs(out, "first", "activate_draft_ease")[1]
    counts = dict.fromkeys(("selected", "rejected", "invalid_parent", "no_ease"), 0)
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        rec = checked(head / "project", pf, i)
        status, src = prepare(text["geometry"][i - 1], rec["drawings"]["geometry"])
        counts[status] += 1
        row = {"rank": i, "source": h, "input": pf[name], "status": status}
        if src is not None:
            _, parent, ops, j = src
            row.update(index=j, steps=execute(parent, ops, j))
        if pilot and i <= 120 and row != checked(out, pilot, i):
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        files[name] = digest(out / name)
        if i % 50 == 0:
            print(i, flush=True)
    print(counts, flush=True)
    finish(out, part, files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("validation", type=Path)
    p.add_argument("head", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
