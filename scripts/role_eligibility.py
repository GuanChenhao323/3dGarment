"""Measure how many mask differences can affect the whole-design endpoints."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_role_support import METHODS
from paired8_transfer import private
from predict_stitch_program import digest

AUDIT = "43b54927ff54605a441f85b7b8c16d130c6f643f4291435431d0a0cfdab95f7d"


def tabulate(rows):
    result = []
    for population in ("all", "edited", "different"):
        for eligible in (0, 1):
            group = [
                (a, b)
                for a, b in rows
                if b["counts"]["E"]["complete"] == eligible
                and (
                    population == "all"
                    or (
                        bool(a["changes"]["supported"])
                        if population == "edited"
                        else a["changes"]["supported"] != a["changes"]["shift"]
                    )
                )
            ]
            for m in METHODS:
                totals = {
                    k: sum(b["counts"][m][k] for _, b in group)
                    for k in ("n", "match", "exact", "three", "full_rule")
                }
                counts = {
                    k: sum(a["scores"][m][k] for a, _ in group)
                    for k in ("t2", "verified", "joint")
                }
                counts["local"] = sum(
                    sum(
                        bool(t[m])
                        and all(
                            t[m][x]
                            for x in ("remap", "length", "role", "amount", "own")
                        )
                        for t in a["targets"]
                    )
                    for a, _ in group
                )
                result.append(
                    {
                        "subset": population,
                        "complete": eligible,
                        "method": m,
                        "cases": len(group),
                        **totals,
                        **counts,
                    }
                )
    return result


def run(root, published):
    private(root)
    a = root / "grade_role_support"
    b = root / "audit_role_support"
    if digest(b / "all/done.json") != AUDIT:
        raise ValueError("Audit drift")
    ga, ia = inputs(a, "all", "grade_role_support")
    gb, ib = inputs(b, "all", "audit_role_support")
    if any(ga[k] != gb[k] for k in ("inputs", "draws", "refs", "plan")):
        raise ValueError("Archive mismatch")
    rows = []
    for i in range(1, 501):
        x, y = checked(a, ia, i), checked(b, ib, i)
        if x["input"][0] != y["input"]:
            raise ValueError("Mismatched drawing")
        for m, r in y["counts"].items():
            if (
                r["complete"] != y["counts"]["E"]["complete"]
                or r["three"]
                != sum(bool(t[m] and t[m]["amount"]) for t in x["targets"])
                or x["scores"][m]["verified"] > r["complete"]
                or x["scores"][m]["joint"] > r["full_rule"]
            ):
                raise ValueError("Inconsistent scores")
        if x["changes"]["supported"] == x["changes"]["shift"] and (
            x["scores"]["S"] != x["scores"]["R"]
            or any(t["S"] != t["R"] for t in x["targets"])
        ):
            raise ValueError("Invariant mask changed outcome")
        rows.append((x, y))
    body = render(tabulate(rows))
    k = "role_support_eligibility.csv"
    out = root / "role_eligibility" / "all" / k
    if published or out.exists():
        if out.read_bytes() != body or (
            published and Path("reports", k).read_bytes() != body
        ):
            raise ValueError("Table drift")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("xb") as f:
            f.write(body)
    print(digest(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--published", action="store_true")
    run(**vars(ap.parse_args()))
