"""Group paired verified outcomes by reference topology with and without free subdivisions."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_cross_topology import sensitivity
from grade_stitch_vertex import PAIRS, sealed
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import write


def cluster(rows, kind, m, a, n, b, key):
    by = Counter()
    wins = losses = 0
    for r in rows:
        x = r[m][a][key]
        y = r[n][b][key]
        if x not in (0, 1) or y not in (0, 1):
            raise ValueError("Expected verification flag")
        wins += x > y
        losses += y > x
        by[r[kind]] += x - y
    return {"higher": wins, "lower": losses, **sensitivity(list(by.values()))}


def run(paired, refs, raw, gate, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    proof = read(gate / "protocol.json")
    original = read(raw / "protocol.json")
    if (
        proof["full"]
        or proof["raw"] != digest(raw / "protocol.json")
        or proof["code"] != digest(Path(__file__).with_name("grade_stitch_vertex.py"))
        or proof["helpers"] != signature(proof["helpers"])
        or original["refs"] != digest(refs)
    ):
        raise ValueError("Wrong cohort")
    dg = sealed(gate, part)
    dr = sealed(raw, part)
    rows = []
    for i, c in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        name = f"case_{i:03d}.json"
        r = read(gate / name)
        if (
            dg[name] != digest(gate / name)
            or dr[name] != r["raw"]
            or r["rank"] != i
            or r["source"] != digest(gate / "protocol.json")
        ):
            raise ValueError("Unsealed row")
        ref = structure(json.loads(c["geometry_text"]))
        rows.append(
            {**r, "exact": contour_key(*ref), "collapsed": contour_key(*ref, True)}
        )
    table = []
    for tag, g in groups(rows):
        for kind in ("exact", "collapsed"):
            for m, a, n, b in PAIRS:
                for key in ("verified", "exact_verified"):
                    table.append(
                        {
                            "support": tag,
                            "n": len(g),
                            "kind": kind,
                            "drawing": m,
                            "method": a,
                            "baseline": n,
                            "control": b,
                            "metric": key,
                            **cluster(g, kind, m, a, n, b, key),
                        }
                    )
    out.mkdir(exist_ok=True, parents=True)
    write(out / "summary.csv", table)
    record_json(
        out / "done.json",
        {
            "code": digest(Path(__file__)),
            "input": digest(gate / part / "done.json"),
            "helpers": signature(
                (
                    "stitch_topology",
                    "grade_stitch_vertex",
                    "audit_cross_topology",
                    "audit_bounded_gathers",
                )
            ),
            "summary": digest(out / "summary.csv"),
        },
    )
    print("complete", len(rows), len(table), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "raw", "gate", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
