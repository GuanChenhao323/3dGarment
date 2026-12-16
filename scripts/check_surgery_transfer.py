"""Test the sealed planar edits against external topology, after serialization."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from decode_jacket_headers import folder, panel_cases
from direct_gather_mode import finish
from draw_port_stream import checked
from external_8b_capacity import GRADES, archived, population
from grade_external_8b import truth
from grade_jacket_headers import adjacency, sewn
from guard_cut_geometry import failures
from measure_external_fronts import jacket, key
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import decoded

from sewable.core.pattern import Pattern
from sewable.gen.stitch_program import compact


def profile(p):
    graph = decoded(p)
    if not adjacency(graph):
        raise ValueError("Unexpected graph")
    return {
        "order": compact(sewn(graph)),
        "sizes": sorted(graph[0].values()),
        "exact": compact(key(graph)),
    }


def audit(x):
    p = Pattern.from_json(x["drawing"])
    result = profile(p)
    if result["order"] != compact(x["order"]) or len(x["operations"]) != 4:
        raise ValueError("Serialization changed edges")
    return dict(
        **result,
        cut=int(not failures(p)),
        directed=int(all(residual(p, o) <= 3 for o in x["operations"])),
        original=x["directed"],
    )


def summarize(rows, refs):
    out = []
    for tag in ("all", "source_clean"):
        group = [r for r in rows if tag == "all" or r["clean"]]
        items = [x for r in group for x in r["edits"]]

        def ok(x):
            return x["directed"] and x["cut"] and x["original"]

        good = [x for x in items if ok(x)]
        rec = {
            "support": tag,
            "designs": len(group),
            "edits": len(items),
            "cut": sum(x["cut"] for x in items),
            "changed": sum(x["directed"] != x["original"] for x in items),
            "good": len(good),
            "sources": sum(any(ok(x) for x in r["edits"]) for r in group),
            "targets": len(refs),
        }
        for k in ("order", "sizes", "exact"):
            a = {compact(x[k]) for x in good}
            b = {compact(x[k]) for x in refs}
            rec["unique_" + k] = len(a)
            rec["reference_" + k] = len(b)
            rec["edits_" + k] = sum(compact(x[k]) in b for x in good)
            rec["covered_" + k] = sum(compact(x[k]) in a for x in refs)
        out.append(rec)
    return {"scores.csv": out}


def run(root, pred, grade, first):
    d = folder(root)
    src = d / "surgery"
    out = d / "surgery_check"
    _, files = inputs(src, "all", "measure_panel_surgery")
    gm, gf = inputs(d / "grade", "all", "grade_jacket_headers")
    if gm["references"] != GRADES or sum(k.startswith("case_") for k in files) != 655:
        raise ValueError("Unexpected source")
    external, pf = population(pred)
    _, tf = archived(grade, GRADES)
    refs = []
    for j, c in enumerate(panel_cases(read(root / "inputs.json")), 1):
        i = c["rank"]
        g = truth(external[i - 1], pf, grade, tf, i)
        if not jacket(g) or checked(d / "grade", gf, j)["external"] != i:
            raise ValueError("Wrong target")
        refs.append(profile(g))
    if len(refs) != 16:
        raise ValueError("Incomplete roster")
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(src / "all/done.json"),
            "grade": digest(d / "grade/all/done.json"),
            "references": GRADES,
            "helpers": signature(
                (
                    "measure_panel_surgery",
                    "grade_jacket_headers",
                    "decode_jacket_headers",
                    "grade_external_8b",
                    "measure_external_fronts",
                    "stitch_topology",
                    "guard_cut_geometry",
                    "solve_local_seam_graph",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "check_surgery_transfer")[1]
    rows = []
    saved = {}
    for j in range(1, 9 if first else 656):
        r = checked(src, files, j)
        name = f"case_{j:03d}.json"
        row = {
            "source": h,
            "rank": j,
            "input": files[name],
            "clean": r["clean"],
            "edits": [audit(x) for x in r["trials"] if x["state"] == "ok"],
        }
        if pilot and j <= 8 and checked(out, pilot, j) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", saved, summarize(rows, refs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "pred", "grade"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
