"""Measure movement for each remaining declaration in the final LP family."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_stitch_vertex import sealed
from guard_cut_geometry import failures
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from probe_free_boundary import radius
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand

EPS = 1e-5


def witness(p, ops):
    sol = radius(p, ops, True)
    if sol is None:
        return {"radius": None, "within": 0, "cut_ok": 0, "solution": None}
    q = restore(p, sol)
    if displacement(p, q) > sol["radius"] + EPS:
        raise ValueError("Exceeded LP radius")
    return {
        "radius": sol["radius"],
        "within": int(sol["radius"] <= 10 + EPS),
        "cut_ok": int(not failures(q)),
        "solution": sol,
    }


def case(d, archive):
    item = d["outputs"]["adaptive"]
    obj = item["closed"]["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    all_ = archive["methods"]["all"]
    orig = archive["methods"]["predicted"]
    if d["rules"] != orig["rules"] or orig["solution"] != item["solution"]:
        raise ValueError("Different model")
    emitted = expand(obj, d["rules"])
    declared = expand(obj, all_["rules"])
    q = restore(p, **all_["solution"]["step"])
    failed = [i for i, o in enumerate(declared) if residual(q, o) > 3]
    if len(failed) != all_["score"]["over"] or displacement(p, q) > 10 + EPS:
        raise ValueError("Replay failed")
    results = {
        k: witness(p, v)
        for k, v in (
            ("emitted", emitted),
            ("declared", declared),
            ("union", emitted + declared),
        )
    }
    single = []
    for j in failed:
        op = declared[j]
        chosen = witness(p, [op])
        single.append(
            {
                "index": j,
                "type": op[0],
                "initial": residual(p, op),
                "after": residual(q, op),
                **chosen,
            }
        )
        if chosen["radius"] is None and results["declared"]["radius"] is not None:
            raise ValueError("Impossible singleton")
        if (
            results["declared"]["radius"] is not None
            and chosen["radius"] > results["declared"]["radius"] + EPS
        ):
            raise ValueError("Nonmonotone radius")
    if (
        not results["emitted"]["within"]
        or (not failed and not results["declared"]["within"])
        or (results["union"]["within"] and not results["declared"]["within"])
    ):
        raise ValueError("Contradictory length solution")
    return {"remaining": int(bool(failed)), "single": single, "bounds": results}


def tables(rows):
    stats = []
    counts = []
    for group in ("all", "remaining"):
        subset = [r for r in rows if group == "all" or r["remaining"]]
        if not subset:
            continue
        for k in ("emitted", "declared", "union"):
            paths = [r["bounds"][k] for r in subset]
            stats.append(
                {
                    "support": group,
                    "method": k,
                    "n": len(paths),
                    "within": sum(a["within"] for a in paths),
                    "within_clean": sum(a["within"] * a["cut_ok"] for a in paths),
                    "infeasible": sum(a["radius"] is None for a in paths),
                    "above_ten": sum(
                        a["radius"] is not None and not a["within"] for a in paths
                    ),
                    "above_twenty": sum(
                        a["radius"] is not None and a["radius"] > 20 + EPS
                        for a in paths
                    ),
                    "above_thirty": sum(
                        a["radius"] is not None and a["radius"] > 30 + EPS
                        for a in paths
                    ),
                }
            )
    for kind in ("all", "seam_equal", "ease", "gather"):
        sel = [
            [s for s in r["single"] if kind == "all" or s["type"] == kind]
            for r in rows
            if r["remaining"]
        ]
        flat = [s for g in sel for s in g]
        counts.append(
            {
                "kind": kind,
                "n": len(sel),
                "affected": sum(bool(g) for g in sel),
                "blocked": sum(any(not t["within"] for t in g) for g in sel),
                "seams": len(flat),
                "seams_blocked": sum(not t["within"] for t in flat),
                "seams_infeasible": sum(t["radius"] is None for t in flat),
            }
        )
    return {"oradius_counts.csv": stats, "oradius_single.csv": counts}


def run(root, first, published):
    private(root)
    prior = root / "orbit_replay"
    meta, versions = inputs(prior, "all", "orbit_replay")
    _, draws = inputs(root / "orbit_draw", "all", "draw_orbit_margin")
    if (
        meta["origins"]
        != [digest(root / k / "all/done.json") for k in ("orbit_grade", "orbit_draw")]
        or len(meta["chosen"]) != 14
    ):
        raise ValueError("Stale input")
    out = root / "orbit_radius"
    plan = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/orbit-radius.md")),
        "helpers": signature(
            (
                "orbit_replay",
                "probe_free_boundary",
                "free_boundary_lengths",
                "minimum_seam_radius",
                "shared_lengths",
                "guard_cut_geometry",
                "score_coupled_images",
                "solve_local_seam_graph",
            )
        ),
        "origin": digest(prior / "all/done.json"),
    }
    if published:
        m, archive = inputs(out, "all", "orbit_radius")
        if m != plan:
            raise ValueError("Changed source")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", plan)
    stamp = digest(out / "protocol.json")
    pilot = None if first else sealed(out, "first")
    rows = []
    saved = {}
    for i in meta["chosen"][:2] if first else meta["chosen"]:
        f = f"case_{i:03d}.json"
        record = checked(prior, versions, i)
        if record["input"][1] != draws[f]:
            raise ValueError("Unpaired")
        result = {
            "source": stamp,
            "rank": i,
            "input": versions[f],
            **case(checked(root / "orbit_draw", draws, i), record),
        }
        if pilot and i in meta["chosen"][:2] and checked(out, pilot, i) != result:
            raise ValueError("Pilot changed")
        if published:
            if checked(out, archive, i) != result:
                raise ValueError("Witness changed")
        else:
            record_json(out / f, result)
        rows.append(result)
        saved[f] = digest(out / f)
    if not first and (
        sum(z["remaining"] for z in rows) != 8
        or sum(len(z["single"]) for z in rows) != 34
    ):
        raise ValueError("Missing failures")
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
