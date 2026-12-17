"""Minimum projection radius for complete Free drawings under privileged declarations."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import optimize, restore
from guard_cut_geometry import failures
from minimum_seam_radius import isolated
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact

SOURCES = {"draw": "draw_conditional_links", "neutral_grade": "grade_neutral_joint"}
FIELDS = (
    "endpoint",
    "direction",
    "coupled",
    "feasible",
    "solver_infeasible",
    "cut_at_ten",
    "clean_at_ten",
    "within_twenty",
    "above_twenty",
    "blocked_plain",
    "blocked_ease",
    "blocked_gather",
)


def evaluate(p, ops):
    if len(ops) != len(p.stitches) or not ops:
        raise ValueError("Incomplete references")
    moving, fixed = isolated(p, ops, 10.0)
    sol = optimize(p, ops, turn=True, hard=True)
    out = dict.fromkeys(FIELDS, 0)
    detail = {"moving": moving, "fixed": fixed, "solution": sol}
    for j in moving:
        kind = ops[j][0]
        out["blocked_" + ("plain" if kind == "seam_equal" else kind)] += 1
    out["solver_infeasible"] = int(sol is None)
    fits = False
    if sol is not None:
        r = sol["radius"]
        q = restore(p, sol)
        err = max(residual(q, op) for op in ops)
        shift = displacement(p, q)
        if shift > r + 1e-5 or err > 3.00001:
            raise ValueError("Invalid hard witness")
        detail.update(peak_mm=shift, worst_mm=err)
        fits = r <= 10.000001
        if fits:
            if fixed:
                raise ValueError("Bound excludes a witness")
            out["cut_at_ten"] = int(bool(failures(q)))
            out["clean_at_ten"] = 1 - out["cut_at_ten"]
        elif r <= 20.000001:
            out["within_twenty"] = 1
        else:
            out["above_twenty"] = 1
    if moving:
        out["endpoint"] = 1
    elif fixed:
        out["direction"] = 1
    elif not fits:
        out["coupled"] = 1
    else:
        out["feasible"] = 1
    return out, detail


def measure(b, g):
    z = g["scores"]["declared"]
    if not z["complete"]:
        return {"group": "incomplete", "scores": dict.fromkeys(FIELDS, 0)}
    raw = b["drawings"][b["owners"]["joint"]]["free"]["drawing"]
    p = parse_output(compact(raw["geometry"]), "geometry")[0]
    proof = g["proof"]
    ops = proof["privileged"]["ops"]
    if not len(proof["initial"]["ops"]) == len(ops) == z["matched"]:
        raise ValueError("Wrong ops")
    old = restore(p, **proof["privileged"]["solution"]["step"])
    if sum(residual(old, o) > 3 for o in ops) != z["over"]:
        raise ValueError("Changed baseline")
    scores, detail = evaluate(p, ops)
    if z["directed"] and not scores["feasible"]:
        raise ValueError("Excludes original solve")
    group = (
        "verified" if z["verified"] else "directed_only" if z["directed"] else "miss"
    )
    return {"group": group, "scores": scores, "detail": detail}


def tables(rows):
    table = []
    for tag in ("all", "unseen"):
        subset = [r for r in rows if tag in r["tags"]]
        for group in ("incomplete", "verified", "directed_only", "miss"):
            g = [r for r in subset if r["group"] == group]
            totals = {k: sum(r["scores"][k] for r in g) for k in FIELDS}
            if group != "incomplete" and sum(totals[k] for k in FIELDS[:4]) != len(g):
                raise ValueError("Invalid partition")
            table.append(dict(support=tag, group=group, n=len(g), **totals))
    if len(rows) == 500 and [x["n"] for x in table] != [319, 100, 1, 80, 105, 0, 0, 6]:
        raise ValueError("Different cohorts")
    return {"scores.csv": table}


def run(root, first, published):
    private(root)
    out = root / "neutral_radius"
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    m = src["neutral_grade"][0]
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    if m["sources"]["draw"] != hashes["draw"]:
        raise ValueError("Mixed inputs")
    meta = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/neutral-radius.md")),
        "sources": hashes,
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "minimum_seam_radius",
                    "seam_reach",
                    "free_boundary_lengths",
                    "shared_lengths",
                )
            ),
        },
    }
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        if old != meta:
            raise ValueError("Different inputs")
        rows = [checked(out, f, i) for i in range(1, 501)]
        raw = render(tables(rows)["scores.csv"])
        if (
            raw != (out / "all/scores.csv").read_bytes()
            or raw != Path("reports/neutral_radius.csv").read_bytes()
        ):
            raise ValueError("Changed totals")
        print("verified radius")
        return
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        b, g = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if g["input"]["draw"] != sig["draw"]:
            raise ValueError("Changed draft")
        rows.append({"rank": i, "tags": g["tags"], "input": sig, **measure(b, g)})
    data = tables(rows)
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    saved = {}
    for row in rows:
        row["source"] = digest(out / "protocol.json")
        i = row["rank"]
        name = f"case_{i:03d}.json"
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot changed")
        record_json(out / name, row)
        saved[name] = digest(out / name)
    finish(out, "first" if first else "all", saved, data)
    print(render(data["scores.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
