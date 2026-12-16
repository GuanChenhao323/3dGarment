"""Read-only reconstruction of the five-arm comparison from private receipts."""

import argparse
from pathlib import Path

from check_plan_evidence import check_design, render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_bounded_centers import SOURCES, tables
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest


def run(root, published):
    private(root)
    out = root / "bounded_grade"
    meta, files = inputs(out, "all", "grade_bounded_centers")
    pilot = inputs(out, "first", "grade_bounded_centers")[1]
    for k, v in meta["modules"].items():
        if digest(Path("sewable", k + ".py")) != v:
            raise ValueError("Module drift")
    src = {k: inputs(root / k, "all", v)[1] for k, v in SOURCES.items()}
    if meta["sources"] != {k: digest(root / k / "all/done.json") for k in SOURCES}:
        raise ValueError("Different upstream sources")
    rows = []
    keys = set()
    for i in range(1, 501):
        name = f"case_{i:03d}.json"
        keys.add(name)
        z = checked(out, files, i)
        old = checked(root / "curve_grade", src["curve_grade"], i)
        if z["input"] != {k: v[name] for k, v in src.items()} or (
            i in PILOT and files[name] != pilot[name]
        ):
            raise ValueError("Changed row")
        if any(z[k] != old[k] for k in ("target", "reason", "tags")) or any(
            z[f][k] != v for f in ("raw", "scores") for k, v in old[f].items()
        ):
            raise ValueError("Comparison changed")
        check_design(z["scores"])
        if set(z["scores"]) != {
            "free",
            "shape",
            "graph",
            "bounded_shape",
            "bounded_graph",
        }:
            raise ValueError("Missing head")
        for k, ev in z["scores"].items():
            raw = z["raw"][k]
            if ev["valid"] and raw["over"] - ev["fixed"] + ev["harmed"] != ev["over"]:
                raise ValueError("Inconsistent residual")
        rows.append(z)
    results = tables(rows, False)
    for name, table in results.items():
        raw = render(table)
        keys.add("all/" + name)
        if (out / "all" / name).read_bytes() != raw:
            raise ValueError("Stale aggregate")
        if published and Path("reports", "bounded_centers_" + name).read_bytes() != raw:
            raise ValueError("Published CSV mismatch")
    if set(files) != keys or len({r["target"] for r in rows}) != 325:
        raise ValueError("Unverified evidence")
    print("verified", len(rows), len(results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
