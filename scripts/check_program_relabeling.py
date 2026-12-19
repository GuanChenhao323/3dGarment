"""Cross-check the movement-independent bound against every archived geometric grade."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_four_free import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from seam_fragments import signature


def audit(g, r):
    if g["input"] != r["input"] or any(
        g[k] != r[k] for k in ("rank", "unseen", "novel", "opportunity")
    ):
        raise ValueError("Unpaired grades")
    paths = []
    for p, q in zip(g["paths"], r["paths"], strict=True):
        why = q["methods"]["separate"]["reason"]
        graph = int(why not in ("count", "graph"))
        possible = int(why in ("possible", "missing", "unresolved"))
        if (
            p["full_rule"] > possible
            or p["complete"] > graph
            or p["incidence"] > graph
            or (why == "count") == bool(p["stitches"])
        ):
            raise ValueError("A recovered program was excluded")
        if graph * p["both"] != p["incidence"] or why in ("missing", "unresolved"):
            raise ValueError("Inconsistent active graph")
        paths.append(
            {
                "mapped": graph,
                "possible": possible,
                "complete": p["complete"],
                "eligible_complete": possible * p["complete"],
                "full_rule": p["full_rule"],
                "incidence_possible": p["incidence"] * possible,
                "incidence_complete": p["incidence"] * p["complete"],
                "incidence_verified": p["incidence"] * p["verified"],
                "incidence_joint": p["incidence"] * p["joint"],
                "isolated_complete": (1 - p["incidence"]) * p["complete"],
                "isolated_verified": (1 - p["incidence"]) * p["verified"],
                "isolated_joint": (1 - p["incidence"]) * p["joint"],
                "verified": p["verified"],
                "eligible_verified": possible * p["verified"],
                "joint": p["joint"],
                "exact_joint": p["exact_joint"],
            }
        )
    return {
        "paths": paths,
        **{k: g[k] for k in ("rank", "unseen", "novel", "opportunity")},
    }


def tables(rows, first):
    scores = []
    for tag, n in SUPPORT.items():
        group = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(group) != n:
            raise ValueError("Changed cohort")
        if not group:
            continue
        for width in (1, 4):
            sequences = [r["paths"][:width] for r in group]
            for unit in ("design", "plan"):
                agg = max if unit == "design" else sum
                counts = {
                    k: sum(agg(t[k] for t in seq) for seq in sequences)
                    for k in sequences[0][0]
                }
                scores.append(
                    {
                        "support": tag,
                        "width": width,
                        "unit": unit,
                        "n": len(group) * (1 if unit == "design" else width),
                        **counts,
                    }
                )
    return {"relabel_cross.csv": scores}


def run(root, first, published):
    private(root)
    a, b = root / "four_free_grade", root / "relabel_exact"
    ga, gf = inputs(a, "all", "grade_four_free")
    rb, rf = inputs(b, "all", "resolve_program_symmetry")
    if any(ga[k] != rb[k] for k in ("paired", "origin", "refs")):
        raise ValueError("Different experiments")
    out = root / "relabel_cross"
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            ("grade_four_free", "program_relabeling", "marginal_draw")
        ),
        "inputs": [digest(t / "all/done.json") for t in (a, b)],
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        rows.append(
            {
                "input": [gf[name], rf[name]],
                **audit(checked(a, gf, i), checked(b, rf, i)),
            }
        )
    t = tables(rows, first)
    part = "first" if first else "all"
    if not published:
        seal(out, meta, rows, first, t)
    old, index = inputs(out, part, Path(__file__).stem)
    if old != meta:
        raise ValueError("Changed experiment")
    for row in rows:
        if {**row, "source": digest(out / "protocol.json")} != checked(
            out, index, row["rank"]
        ):
            raise ValueError("Inconsistent cross")
    for name, data in t.items():
        path = out / part / name
        if path.read_bytes() != render(data) or (
            published and Path("reports", name).read_bytes() != render(data)
        ):
            raise ValueError("Different result")
        print(name, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        mode.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
