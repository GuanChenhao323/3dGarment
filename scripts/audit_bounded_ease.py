"""Audit changes relative to zero under transferred rules, including genuine directed excess."""

import argparse
import csv
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_completed_pairs import ARMS
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_bounded_ease import METHODS, report
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand


def audit(m, p, d, s, r, g):
    solutions = s["arms"][m]["solutions"]
    scores = {k: g["values"][m + "_" + k] for k in METHODS}
    if not scores["zero"]["valid"] or not scores["zero"]["ease"]:
        if any(scores[k]["over"] != scores["zero"]["over"] for k in METHODS):
            raise ValueError("Effect outside scope")
        return None
    if not all(v["valid"] for v in scores.values()):
        raise ValueError("Cannot pair geometry")
    geometry = d["entries"][d["owners"][m]]["free"]["geometry"]
    base = parse_output(compact(geometry), "geometry")[0]
    guess = expand(geometry, p["pair"][m])
    by_pair = {pair(*o[1:3]): o for o in guess if o[0] == "ease"}
    tr = r["proof"][m]
    if "reuse" in tr:
        tr = r["proof"][tr["reuse"]]
    ops = tr["initial"]["ops"]
    if len(ops) != scores["zero"]["matched"]:
        raise ValueError("Wrong matches")
    hit = {
        j: by_pair[pair(*o[1:3])] for j, o in enumerate(ops) if pair(*o[1:3]) in by_pair
    }
    aligned = {
        j
        for j, o in hit.items()
        if ops[j][0] == "ease" and tuple(ops[j][1]) == tuple(o[1])
    }
    flags = {}
    for k, step in solutions.items():
        q = restore(base, **step["step"])
        bad = {j for j, o in enumerate(ops) if residual(q, o) > 3.0}
        if len(bad) != scores[k]["over"]:
            raise ValueError("Changed reference")
        # This subset passes the actual directed test but fails equality.
        usable = {
            j
            for j in aligned - bad
            if q.edge(tuple(ops[j][1])).length() - q.edge(tuple(ops[j][2])).length()
            > 3.0
        }
        flags[k] = (bad, usable)
    bad0, use0 = flags["zero"]

    def stats(bad, use):
        return {
            "matched_ease_calls": len(hit),
            "aligned": len(aligned),
            "fix": len(bad0 - bad),
            "harm": len(bad - bad0),
            "direct_fix": len((bad0 - bad) & aligned),
            "direct_harm": len((bad - bad0) & aligned),
            "use": len(use),
            "new_use": len(use - use0),
            "lost_use": len(use0 - use),
        }

    return {k: stats(*v) for k, v in flags.items()}


def run(pred, draw, solved, endpoint, grade, out, first):
    part = "first" if first else "all"
    args = [
        (pred, "predict_completed_pairs"),
        (draw, "draw_completed_pairs"),
        (solved, "solve_bounded_ease"),
        (endpoint, "check_completed_pairs"),
        (grade, "grade_bounded_ease"),
    ]
    meta, files = zip(*(inputs(z, part, m) for z, m in args), strict=True)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {**meta[-1]["helpers"], **signature(tuple(m for _, m in args))},
            "source": digest(grade / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    sealed = {}
    rows = []
    evidence = []
    for i in range(1, 9 if first else 501):
        f = out / f"case_{i:03d}.json"
        records = [checked(z, h, i) for (z, _), h in zip(args, files, strict=True)]
        g = records[-1]
        if [g["input"][j] for j in (0, 1, 4, 3)] != [h[f.name] for h in files[:-1]]:
            raise ValueError("Different inputs")
        results = {m: audit(m, *records) for m in ARMS}
        record_json(
            f,
            {
                "rank": i,
                "source": stamp,
                "input": files[-1][f.name],
                "results": results,
            },
        )
        sealed[f.name] = digest(f)
        evidence.append(results)
        del g["proof"]
        rows.append(g)
    for name, table in report(rows).items():
        with (grade / part / name).open() as stream:
            if list(csv.DictReader(stream)) != [
                {k: str(v) for k, v in r.items()} for r in table
            ]:
                raise ValueError("Wrong table")
    table = []
    for m in ARMS:
        eligible = [z[m] for z in evidence if z[m]]
        if not eligible:
            continue
        for k in METHODS:
            totals = {key: sum(z[k][key] for z in eligible) for key in eligible[0][k]}
            table.append(
                {
                    "support": "total",
                    "method": m + "_" + k,
                    "n": len(rows),
                    "eligible": len(eligible),
                    **totals,
                }
            )
    finish(out, part, sealed, {"audit.csv": table} if table else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("pred", "draw", "solved", "endpoint", "grade", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
