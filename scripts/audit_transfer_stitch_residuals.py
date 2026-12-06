"""Test whether the error on the opposite sleeve changes any native stitch-length residual."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from summarize_mixed_export_edits import read as table
from test_paired_release_grading import comparable
from test_published_single_gather_edits import atomic_table

from sewable.core.pattern import load_garmentcode


def run(folder, output):
    if digest(folder / "routes.csv") != read(folder / "protocol.json")["routes"]:
        raise ValueError("Changed registered cuts")
    routes = table(folder / "routes.csv")

    def pattern(row):
        (spec,) = (folder / "cuts" / row["cut"]).glob("*_specification.json")
        return load_garmentcode(read(spec))

    refs = {r["stage"]: pattern(r) for r in routes if r["method"] == "target"}
    rows = []
    for r in routes:
        if r["method"] == "target":
            continue
        target = refs[r["stage"]]
        candidate = pattern(r)
        if not comparable(candidate, target):
            raise ValueError("Different seam topology")
        for st in target.stitches:
            a, b = sorted((st.a, st.b))
            t0, t1 = (target.edge(k).length() for k in (a, b))
            c0, c1 = (candidate.edge(k).length() for k in (a, b))
            rows.append(
                {
                    "stage": r["stage"],
                    "method": r["method"],
                    "panel_a": a[0],
                    "edge_a": a[1],
                    "panel_b": b[0],
                    "edge_b": b[1],
                    "a_delta_mm": c0 - t0,
                    "b_delta_mm": c1 - t1,
                    "residual_delta_mm": (c0 - c1) - (t0 - t1),
                    "ratio_delta": c0 / c1 - t0 / t1,
                }
            )
    atomic_table(output, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assembly", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.assembly, a.output)
