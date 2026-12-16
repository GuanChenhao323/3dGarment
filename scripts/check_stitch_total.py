"""Rebuild the one-count intervention tables from private design records."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from constrain_stitch_total import tables, total
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest


def check(root):
    private(root)
    plans = root / "plans_degree"
    pred = root / "forecast_total"
    grade = root / "grade_total"
    _, pf = inputs(plans, "all", "plan_mask_degrees")
    m, ff = inputs(pred, "all", "constrain_stitch_total")
    g, gf = inputs(grade, "all", "constrain_stitch_total")
    if not (
        g["forecast"] == digest(pred / "protocol.json")
        and m["plans"] == g["plans"] == digest(plans / "all/done.json")
        and m["plan"] == g["plan"] == digest(Path("docs/stitch-total.md"))
    ):
        raise ValueError("Provenance changed")
    rows = []
    for i in range(1, 501):
        name = f"case_{i:03d}.json"
        d = checked(plans, pf, i)["plans"]
        f = checked(pred, ff, i)
        r = checked(grade, gf, i)
        if not (
            r["forecast"] == ff[name]
            and f["input"] == r["input"] == pf[name]
            and total(d["degree"]) == f["count"]
        ):
            raise ValueError("Unpaired cases")
        for k, a in (("forecast", f), ("reference", r)):
            p = a["plan"]
            score = r["results"][k]
            if not p.get("actions"):
                if not p.get("error") or score["valid"]:
                    raise ValueError("Rejection missing")
                continue
            if total(p) != a["count"] or score["stitches"] != int(
                a["count"] == r["count"]
            ):
                raise ValueError("Total mismatch")
            if (
                a["count"] == total(d["joint"])
                and p["actions"] != d["joint"]["actions"]
            ):
                raise ValueError("Unnecessary change")
        rows.append(r)
    for k, v in tables(rows).items():
        if (
            render(v) != (grade / "all" / k).read_bytes()
            or render(v) != Path("reports", "stitch_total_" + k).read_bytes()
        ):
            raise ValueError("Changed table " + k)
    print("500 paired cases and both tables verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    check(**vars(p.parse_args()))
