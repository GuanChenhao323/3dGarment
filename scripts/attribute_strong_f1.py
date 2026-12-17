"""Post hoc panel vs edge attribution by crossing the two evaluators' panel assignments."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_stronger import RECEIPTS
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature

from sewable.eval.metrics import match_panels, stitch_f1
from sewable.gen.stitch_program import compact

GRADE = "9769a2393a54112e4e2840280569c123d7fe4c26bc2c4f89c3940762e9a27a6f"


def cross(old, new, gt, scores):
    if old["stitches"] != new["stitches"]:
        raise ValueError("Stitches changed")
    v = [parse_output(compact(o), "geometry")[0] for o in (old, new)]
    links = [match_panels(p, gt) for p in v]
    same = len({tuple(sorted((a, b) for a, b, _ in t["pairs"])) for t in links}) == 1
    cells = {}
    for j, l in enumerate(links):
        for i, p in enumerate(v):
            z = stitch_f1(p, gt, matching=l)
            val = round(z["f1"] * 1e6)
            if i == j and val != scores[("no_ease", "strong")[i]]["f1_ppm"]:
                raise ValueError("Different independent F1")
            cells[f"p{j}e{i}"] = {"ppm": val, "tp": z["tp"]}
    if same and any(cells[f"p0e{i}"] != cells[f"p1e{i}"] for i in (0, 1)):
        raise ValueError("Identical panel correspondence changed")
    return {"same": int(same), "cells": cells}


def tables(rows):
    result = []
    for tag in ("all", "unseen", "novel"):
        for group in ("all", "same", "changed"):
            part = [
                r
                for r in rows
                if tag in r["tags"]
                and (group == "all" or r["same"] == int(group == "same"))
            ]
            for m in ("ppm", "tp"):
                stats = {
                    k: sum(r["cells"][k][m] for r in part)
                    for k in ("p0e0", "p1e0", "p0e1", "p1e1")
                }
                a, b, c, d = stats.values()
                delta = [r["cells"]["p1e1"][m] - r["cells"]["p0e0"][m] for r in part]
                result.append(
                    {
                        "support": tag,
                        "panels": group,
                        "metric": m,
                        "n": len(part),
                        **stats,
                        "twice_panel": (b - a) + (d - c),
                        "twice_edge": (c - a) + (d - b),
                        "delta": d - a,
                        "higher": sum(x > 0 for x in delta),
                        "lower": sum(x < 0 for x in delta),
                    }
                )
    return {"strong_attribution.csv": result}


def run(root, paired, refs, first, published):
    private(root)
    src = {
        "strong_grade": "grade_stronger",
        "contour_covariance": "contour_covariance",
        "stronger": "draw_stronger",
    }
    parents = {k: inputs(root / k, "all", v) for k, v in src.items()}
    h = {k: digest(root / k / "all/done.json") for k in parents}
    gm = parents["strong_grade"][0]
    if not (
        h["strong_grade"] == GRADE
        and all(
            h[k] == gm["sources"][k] == RECEIPTS[k]
            for k in ("stronger", "contour_covariance")
        )
        and digest(paired / "paired.json") == parents["contour_covariance"][0]["paired"]
    ):
        raise ValueError("Changed input")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "helpers": {**gm["helpers"], **signature(src.values())},
        "metrics": digest(Path("sewable/eval/metrics.py")),
    }
    out = root / "strong_attribution"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        data = tables([checked(out, f, i) for i in range(1, 501)])
        if old != meta or any(
            render(v) != p.read_bytes()
            for k, v in data.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed attribution")
        print("Verified correspondence attribution")
        return
    rows = []
    truth = cohort(paired, refs)
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in parents.items()}
        r, c, b = [checked(root / k, f, i) for k, (_, f) in parents.items()]
        if not all(r["input"][k] == sig[k] for k in ("stronger", "contour_covariance")):
            raise ValueError("Row drift")
        z = cross(
            c["drawings"]["no_ease"]["geometry"],
            b["drawing"]["geometry"],
            reference(truth[i - 1])[0],
            r["scores"],
        )
        rows.append({"rank": i, "tags": r["tags"], "input": sig, **z})
        if i % 100 == 0:
            print("matched", i, flush=True)
    seal(out, meta, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
