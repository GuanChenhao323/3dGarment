"""Replay directed failures and bound reference-only and simultaneous feasibility."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_stitch_vertex import sealed
from neutral_radius import FIELDS, evaluate
from orbit_radius import witness
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand

ARMS = {"graph": "curve_draw", "adaptive": "orbit_draw"}
SOURCES = {
    "curve_draw": "draw_curve_assignment",
    "orbit_draw": "draw_orbit_margin",
    "orbit_grade": "grade_orbit_margin",
}
EXTRA = ("verified", "own", "union", "union_clean", "conflict")


def probe(grade, draw, arm):
    z = grade["scores"][arm]
    if not z["complete"]:
        return {"support": "incomplete"}
    other = "adaptive" if arm == "graph" else "graph"
    group = "shared" if grade["scores"][other]["complete"] else "unique"
    group += "_miss" if z["over"] else "_pass"
    entry = draw["outputs"][arm]
    obj = entry["closed"]["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    truth = grade["proof"][arm]["initial"]
    ops = truth["ops"]
    pred = expand(obj, draw["rules"])
    q = restore(p, **entry["solution"]["step"])
    if (
        len(ops) != z["matched"]
        or len(pred) != len(ops)
        or any(t["source"] != "gt_match" for t in truth["correspondence"])
        or sum(residual(q, o) > 3 for o in ops) != z["over"]
        or sum(residual(q, o) > 3 for o in pred) != z["final_bad"]
    ):
        raise ValueError("Changed requests or residuals")
    scores, proof = evaluate(p, ops)
    union = witness(p, list(ops) + list(pred))
    within = int(union["radius"] is not None and union["radius"] <= 10.000001)
    best = proof["solution"]
    if union["radius"] is not None and (
        best is None or union["radius"] + 1e-5 < best["radius"]
    ):
        raise ValueError("Union easier than the reference")
    if within > scores["feasible"] or (
        not z["over"] and (not scores["feasible"] or (z["self_pass"] and not within))
    ):
        raise ValueError("Witness contradicts projection")
    scores.update(
        verified=z["verified"],
        own=z["self_pass"],
        union=within,
        union_clean=within * union["cut_ok"],
        conflict=scores["feasible"] - within,
    )
    return {"support": group, "scores": scores, "proof": proof, "union": union}


def tables(rows):
    counts = []
    for arm in ARMS:
        for tag in (
            "incomplete",
            "unique_pass",
            "unique_miss",
            "shared_pass",
            "shared_miss",
        ):
            sel = [r[arm] for r in rows if r[arm]["support"] == tag]
            totals = {
                k: sum(x.get("scores", {}).get(k, 0) for x in sel)
                for k in (*FIELDS, *EXTRA)
            }
            if tag != "incomplete" and sum(totals[k] for k in FIELDS[:4]) != len(sel):
                raise ValueError("Partition")
            counts.append(dict(method=arm, support=tag, n=len(sel), **totals))
    paired = []
    shared = [r for r in rows if r["adaptive"]["support"].startswith("shared_")]
    if any(not r["graph"]["support"].startswith("shared_") for r in shared):
        raise ValueError("Unpaired supports")
    for tag, sel in [
        ("shared", shared),
        (
            "both_miss",
            [r for r in shared if all(r[k]["support"] == "shared_miss" for k in ARMS)],
        ),
    ]:
        for metric in ("miss", "endpoint", "feasible", "union", "conflict"):

            def value(item, field=metric):
                if field == "miss":
                    return int(item["support"] == "shared_miss")
                return item["scores"][field]

            edges = [(value(r["graph"]), value(r["adaptive"])) for r in sel]
            paired.append(
                {
                    "support": tag,
                    "metric": metric,
                    "n": len(sel),
                    "both": edges.count((1, 1)),
                    "graph_only": edges.count((1, 0)),
                    "adaptive_only": edges.count((0, 1)),
                    "neither": edges.count((0, 0)),
                }
            )
    return {"sreach_counts.csv": counts, "sreach_pairs.csv": paired}


def run(root, first, published):
    private(root)
    files = {k: inputs(root / k, "all", script)[1] for k, script in SOURCES.items()}
    out = root / "shared_reach"
    plan = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/shared-reach.md")),
        "origin": {k: digest(root / k / "all/done.json") for k in SOURCES},
        "helpers": signature(
            (
                "neutral_radius",
                "orbit_radius",
                "probe_free_boundary",
                "free_boundary_lengths",
                "minimum_seam_radius",
                "shared_lengths",
                "guard_cut_geometry",
                "score_coupled_images",
                "solve_local_seam_graph",
            )
        ),
    }
    if published:
        source, archive = inputs(out, "all", "shared_reach")
        if source != plan:
            raise ValueError("Different inputs")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", plan)
    stamp = digest(out / "protocol.json")
    pilot = None if first else sealed(out, "first")
    rows = []
    saved = {}
    for i in PILOT if first else range(1, 501):
        f = f"case_{i:03d}.json"
        src = {k: checked(root / k, v, i) for k, v in files.items()}
        grade = src["orbit_grade"]
        if (
            any(grade["input"][k] != files[k][f] for k in ARMS.values())
            or src["curve_draw"]["rules"] != src["orbit_draw"]["rules"]
        ):
            raise ValueError("Mixed inputs")
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "source": stamp,
                    "input": files["orbit_grade"][f],
                    **{a: probe(grade, src[k], a) for a, k in ARMS.items()},
                }
            )
        )
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        if published:
            if checked(out, archive, i) != row:
                raise ValueError("Witness drift")
        else:
            record_json(out / f, row)
        saved[f] = digest(out / f)
        rows.append(row)
    if not first:
        for arm, total in (("graph", 191), ("adaptive", 200)):
            names = [r[arm]["support"] for r in rows]
            if (
                names.count("incomplete"),
                names.count("shared_miss"),
                names.count("shared_pass"),
            ) != (500 - total, 67, 119):
                raise ValueError("Changed denominator")
    part = "first" if first else "all"
    rep = tables(rows)
    if not published:
        finish(out, part, saved.copy(), rep)
    for name, data in rep.items():
        path = out / part / name
        if path.read_bytes() != render(data) or (
            published and path.read_bytes() != Path("reports", name).read_bytes()
        ):
            raise ValueError("Table drift")
        saved[part + "/" + name] = digest(path)
        print(name, digest(path))
    if saved != sealed(out, part):
        raise ValueError("Wrong manifest")
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(ap.parse_args()))
