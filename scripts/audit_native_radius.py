"""Diagnose complete native Typed matches with reference instructions only."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from free_boundary_lengths import optimize, restore
from grade_stitch_vertex import as_trace
from grade_typed_links import SUPPORT
from guard_cut_geometry import failures
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from repeat_typed_grade import ALL
from run_free_boundary import grade, mapping_of
from score_coupled_images import cohort
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_chord_cones import intervals, scaffold, solve
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact


def diagnose(d, proof, z, ref, unseen):
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    tr = as_trace(proof["initial"])
    ops = proof["privileged"]["ops"]
    if not (
        len(ops) == len(tr["oracle"]) == len(p.stitches)
        and sorted(map(compact, ops)) == sorted(map(compact, tr["oracle"]))
    ):
        raise ValueError("Incomplete reference")
    q = restore(p, **proof["privileged"]["solution"]["step"])
    if sum(residual(q, op) > 3 for op in ops) != z["over"]:
        raise ValueError("Wrong violations")
    w = optimize(p, ops, turn=True, hard=True)
    r = w["radius"] if w else None
    if w:
        hard = restore(p, w)
        if any(residual(hard, op) > 3.00001 for op in ops):
            raise ValueError("Bad LP witness")
    blocked = intervals(scaffold(p)[1], ops, 10)
    excluded = r is None or r > 10.00001
    if (blocked and not excluded) or (excluded and z["directed"]):
        raise ValueError("Inconsistent budget")
    result = {
        "radius": r,
        "blocks": blocked,
        "excluded": int(excluded),
        "declared": z["verified"],
        "miss": int(not z["directed"]),
    }
    if unseen and not blocked:
        a, status, peak, path = solve(p, ops, 10)
        extra = {"status": status, "peak": peak, "path": path, "verified": 0}
        if a is not None:
            extra["cut"] = int(bool(failures(a)))
            if not extra["cut"]:
                ctx = mapping_of(p, ref, tr)
                scored, detail = grade(
                    a,
                    ctx,
                    tr,
                    {
                        "complete": 1,
                        "matched": len(ops),
                        "t1_fail": 0,
                        "cut_directed": 1,
                    },
                )
                extra.update(scored, proof=detail)
        result["rotation"] = extra
    return result


def totals(rows, first):
    table = []
    for tag, n in SUPPORT.items():
        group = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(group) != n:
            raise ValueError("Denominator")
        if not group:
            continue
        for s in ALL:
            cases = [r["runs"][s] for r in group if r["runs"][s]]
            blocked = [z for r in cases for z in r["blocks"]]
            rotations = [r["rotation"] for r in cases if "rotation" in r]
            table.append(
                {
                    "support": tag,
                    "n": len(group),
                    "seed": s,
                    "complete": len(cases),
                    "verified": sum(r["declared"] for r in cases),
                    "miss": sum(r["miss"] for r in cases),
                    "outside": sum(r["excluded"] for r in cases),
                    "infeasible": sum(r["radius"] is None for r in cases),
                    "over20": sum(
                        r["radius"] is not None and r["radius"] > 20.00001
                        for r in cases
                    ),
                    "blocked": sum(bool(r["blocks"]) for r in cases),
                    **{
                        k: sum(z["kind"] == k for z in blocked)
                        for k in ("seam_equal", "ease", "gather")
                    },
                    "tried": len(rotations),
                    "constructed": sum("cut" in x for x in rotations),
                    "clean": sum(x.get("cut", 1) == 0 for x in rotations),
                    "passed": sum(x["verified"] for x in rotations),
                }
            )
    return {"nativebound_radius.csv": table}


def run(root, paired, refs, first, published):
    private(root)
    a = root / "forest_patterns"
    b = root / "forest_verification"
    _, f = inputs(a, "all", "draw_forest_programs")
    m, g = inputs(b, "all", "grade_forest_programs")
    if (
        m["refs"] != digest(refs)
        or m["paired"] != digest(paired / "paired.json")
        or m["origin"] != digest(a / "protocol.json")
    ):
        raise ValueError("Different evaluation")
    truth = cohort(paired, refs)
    out = root / "forest_radius_v2"
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "draw_forest_programs",
                "grade_forest_programs",
                "free_boundary_lengths",
                "solve_chord_cones",
                "run_free_boundary",
                "bound_free_seams",
                "marginal_draw",
            )
        ),
        "origin": [digest(p / "all/done.json") for p in (a, b)],
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        d = checked(a, f, i)
        r = checked(b, g, i)
        if r["input"][0] != f[name]:
            raise ValueError("Different drawings")
        cache = {}
        runs = {}
        for s in ALL:
            j = d["entries"][d["runs"][s]["pair"]]["draft"]
            z = r["scores"][s]["declared"]
            if not z["complete"]:
                runs[s] = None
                continue
            if j not in cache:
                cache[j] = diagnose(
                    d["drawings"][j], r["proofs"][j], z, truth[i - 1], r["unseen"]
                )
            runs[s] = cache[j]
        rows.append(
            {
                "rank": i,
                "input": [f[name], g[name]],
                "runs": runs,
                "unseen": r["unseen"],
                "novel": r["novel"],
            }
        )
    part = "first" if first else "all"
    t = totals(rows, first)
    if not published:
        seal(out, meta, rows, first, t)
    old, idx = inputs(out, part, Path(__file__).stem)
    if old != meta:
        raise ValueError("Changed protocol")
    for r in rows:
        expected_row = json.loads(
            compact(
                {
                    **r,
                    "source": digest(out / "protocol.json"),
                }
            )
        )
        if checked(out, idx, r["rank"]) != expected_row:
            raise ValueError("Changed certificate")
        first_attempt = root / "forest_radius"
        if first_attempt.exists():
            original = checked(
                first_attempt,
                read(first_attempt / part / "done.json")["files"],
                r["rank"],
            )
            original["source"] = expected_row["source"]
            if original != expected_row:
                raise ValueError("Different numerical result after JSON normalization")
    for k, v in t.items():
        path = out / part / k
        if (
            path.read_bytes() != render(v)
            or published
            and Path("reports", k).read_bytes() != render(v)
        ):
            raise ValueError("Different tables")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
