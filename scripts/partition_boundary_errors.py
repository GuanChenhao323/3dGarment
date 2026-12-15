"""Partition nominal panel errors by the finest matching anonymous seam structure."""

import argparse
import csv
import sys
from pathlib import Path

from audit_boundary_bundles import ARMS, SUPPORT
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from predict_stitch_program import digest

BINS = ("incidence", "sewn_order", "oriented", "collapsed", "exact")
REASONS = ("wrong_roster", "wrong_length", "wrong_mask", "wrong_links", "named_exact")


def partition(a, b):
    flags = [b[k] for k in BINS]
    reasons = [k for k in REASONS if a[k]]
    if (
        len(reasons) != 1
        or flags != sorted(flags, reverse=True)
        or any(t not in (0, 1) for t in flags)
    ):
        raise ValueError("Inconsistent stages")
    if (a["incidence"], a["exact"]) != (b["incidence"], b["exact"]):
        raise ValueError("Inconsistent graph")
    return reasons[0], next((k for k in BINS if not b[k]), "matched")


def tables(rows):
    out = []
    for tag in SUPPORT:
        group = [r for tags, r in rows if tag in tags]
        for arm in ARMS:
            for reason in REASONS:
                bins = [r[arm][1] for r in group if r[arm][0] == reason]
                out.append(
                    dict(
                        support=tag,
                        arm=arm,
                        reason=reason,
                        n=len(bins),
                        **{k: bins.count(k) for k in (*BINS, "matched")},
                    )
                )
    return out


def run(grade, audit):
    _, gf = inputs(grade, "all", "grade_boundary_bundles")
    am, af = inputs(audit, "all", "audit_boundary_bundles")
    if am["sources"][1] != digest(grade / "all/done.json"):
        raise ValueError("Mixed sources")
    rows = []
    for i in range(113, 501):
        a = checked(audit, af, i)
        g = checked(grade, gf, i)
        if a["grade"] != gf[f"case_{i:03d}.json"] or a["tags"] != g["tags"]:
            raise ValueError("Wrong rank")
        rows.append(
            (g["tags"], {k: partition(a["results"][k], g["results"][k]) for k in ARMS})
        )
    return tables(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("grade", "audit"):
        p.add_argument(arg, type=Path)
    records = run(**vars(p.parse_args()))
    writer = csv.DictWriter(
        sys.stdout, fieldnames=list(records[0]), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(records)
