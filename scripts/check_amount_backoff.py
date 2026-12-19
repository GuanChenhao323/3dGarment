"""Verify immutable role sequences and count training address fallbacks."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_contour_amounts import DRAW, LOCK
from predict_stitch_program import digest
from project_contour_amounts import READERS, ROLES
from trace_paired_policy_disagreement import operations


def audit(root, draw):
    plans = root / "plans"
    if (
        digest(plans / "all/done.json") != LOCK
        or digest(draw / "all/done.json") != DRAW
    ):
        raise ValueError("Wrong drawings")
    _, sf = inputs(plans, "all", "project_contour_amounts")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    totals = {k: [0, 0, 0, 0] for k in ROLES}
    changes = {(k, m): [0, 0] for k in ROLES for m in READERS}
    for i in range(1, 501):
        r = checked(plans, sf, i)
        old = checked(draw, df, i)["drawings"]["program"]
        if r["input"] != df[f"case_{i:03d}.json"] or bool(r["key"]) == (
            "invalid" in old
        ):
            raise ValueError("Changed generation")
        if not r["key"]:
            continue
        for role in ROLES:
            ops = operations(old, role)
            sizes = r["backoff"][role]
            if sum(sizes) != sum(x[0] != "seam_equal" for x in ops):
                raise ValueError("Unexpected count")
            totals[role] = [u + v for u, v in zip(totals[role], sizes, strict=True)]
            for k in READERS:
                owner = r["owners"][role + "_" + k]
                new = (
                    r["solutions"][owner]["operations"]
                    if owner in r["solutions"]
                    else operations(old, owner)
                )
                if [x[:3] for x in new] != [x[:3] for x in ops]:
                    raise ValueError("Changed roles")
                changes[role, k][0] += int(ops != new)
                changes[role, k][1] += sum(
                    a != b for a, b in zip(ops, new, strict=True)
                )
    print("source,sized,named,words,type_only,reader,changed_designs,changed_numbers")
    for (role, k), values in changes.items():
        print(role, *totals[role], k, *values, sep=",")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "draw"):
        p.add_argument(k, type=Path)
    audit(**vars(p.parse_args()))
