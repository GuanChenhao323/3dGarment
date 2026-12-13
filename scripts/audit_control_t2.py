"""Partition the observed T2 difference, keeping all original decisions fixed."""

import argparse
from pathlib import Path

from check_control_exports import extract
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_stitch_program import digest, record_json
from score_stitch_program import checked as check_seams
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from trace_generated_assembly import graph_for

from sewable.eval.sewability import t2_from_report
from sewable.gen.stitch_program import compact


def audit(records, m):
    sc = records[-1]["scores"][m]
    result = {k: sc[k] for k in ("valid", "complete", "verified", "t2")}
    result.update(
        directed_clean=0, matched_clean=0, default_fail=0, other_fail=0, unmatched=0
    )
    if not sc["valid"]:
        return result
    e, ops = extract(m, *records)
    q = restore(
        parse_output(compact(e["drawing"]["geometry"]), "geometry")[0],
        **e["solution"]["step"],
    )
    preds = {pair(s.a, s.b) for s in q.stitches}
    mapped = {pair(*o[1:3]) for o in ops}
    missing = preds - mapped
    if (
        not mapped <= preds
        or len(mapped) != sc["matched"]
        or (missing and sc["complete"])
    ):
        raise ValueError("Changed address set")
    if sum(residual(q, o) > 3 for o in ops) != sc["over"]:
        raise ValueError("Changed matched errors")
    graph = graph_for(q, [*ops, *(["seam_equal", a, b] for a, b in sorted(missing))])
    report, valid, seen = check_seams(q, graph)
    if seen != preds or int(bool(mapped) and t2_from_report(report)) != sc["t2"]:
        raise ValueError("Changed T2 verdict")
    clean = bool(mapped) and mapped <= valid
    fail = bool(missing - valid)
    result.update(
        matched_clean=int(clean),
        directed_clean=int(bool(mapped) and not sc["over"]),
        unmatched=len(missing),
        default_fail=int(clean and fail),
        other_fail=int(clean and not fail and not sc["t2"]),
    )
    return result


def group(a, b):
    if a["valid"] != b["valid"]:
        raise ValueError("Different failures")
    if not a["valid"]:
        return "invalid"
    if a["complete"] and b["complete"]:
        return "both"
    if a["complete"]:
        return "only_separate"
    return "only_equal" if b["complete"] else "neither"


def report(rows):
    table = []
    for tag in ("all", "both", "neither", "only_equal", "only_separate", "invalid"):
        g = [r for r in rows if tag == "all" or r["subset"] == tag]
        for m, b in (("separate", "equal"), ("equal", "separate")):
            totals = {k: sum(r[m][k] for r in g) for k in rows[0][m]}
            table.append(
                {
                    "support": "total",
                    "method": m,
                    "subset": tag,
                    "n": len(rows),
                    "eligible": len(g),
                    **totals,
                    "t2_only": sum(r[m]["t2"] > r[b]["t2"] for r in g),
                    "default_on_loss": sum(
                        r[m]["default_fail"] * r[b]["t2"] for r in g
                    ),
                    "verified_only": sum(
                        r[m]["verified"] > r[b]["verified"] for r in g
                    ),
                }
            )
    return {"attribution.csv": table}


def run(draw, vec, base, source, grade, controls, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    roots = [draw, vec, base, source, grade, controls]
    names = (
        "draw_geometry_controls",
        "draw_panel_vectors",
        "grade_panel_vectors",
        "draw_signed_feed",
        "grade_signed_feed",
        "grade_geometry_controls",
    )
    archives = [inputs(p, "all", k) for p, k in zip(roots, names, strict=True)]
    if archives[-1][0]["inputs"] != [digest(p / "protocol.json") for p in roots[:-1]]:
        raise ValueError("Different sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    *names,
                    "check_control_exports",
                    "trace_generated_assembly",
                    "solve_local_seam_graph",
                    "free_boundary_lengths",
                    "score_stitch_program",
                    "compare_visible_repairs",
                )
            ),
            "inputs": [digest(p / "all/done.json") for p in roots],
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        v = [checked(p, h, i) for p, (_, h) in zip(roots, archives, strict=True)]
        if v[-1]["input"] != [h[name] for _, h in archives[:-1]]:
            raise ValueError("Changed case")
        a, b = [audit(v, m) for m in ("separate", "equal")]
        row = {
            "source": stamp,
            "rank": i,
            "subset": group(a, b),
            "separate": a,
            "equal": b,
        }
        record_json(out / name, row)
        rows.append(row)
        files[name] = digest(out / name)
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("draw", "vec", "base", "source", "grade", "controls", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
