"""Check the pointwise joint limit against all six readers and the independent role audit."""

import argparse
from collections import Counter
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_masked_seams import ALL, ARMS
from grade_symmetric_execution import small


def check(g, a, l):
    if (
        g["input"] != l["input"]
        or a["input"] != [g["input"][i] for i in (2, 1)]
        or g["unseen"] != l["unseen"]
    ):
        raise ValueError("Unpaired inputs")
    counts = Counter()
    for arm in ARMS:
        u = a[arm]
        v = l[arm]
        if bool(v) != bool(u["complete"]):
            raise ValueError("Changed complete set")
        for k in ALL:
            r = g[arm][k]
            hits = [s["hits"][k] for s in u["matches"]]
            if (u["complete"], u["rejected"], len(hits)) != (
                r["complete"],
                r["generation_rejected"],
                r["matched"],
            ):
                raise ValueError("Support changed")
            if r["solver_failed"] or r["relation_rejected"]:
                raise ValueError("Missing score")
            if any(
                sum(z[j] for z in hits) != r[name]
                for j, name in enumerate(("kind", "side", "correct"))
            ):
                raise ValueError("Stitch audit drift")
            if not v:
                if r["full_rule"] or r["joint"] or r["verified"]:
                    raise ValueError("Success on incomplete drawing")
                continue
            if k in v["controls"] and v["controls"][k] != r:
                raise ValueError("Changed control")
            oracle = small(v["roles"])
            if r["side"] == r["matched"]:
                counts[arm, k] += 1
                if r != oracle:
                    raise ValueError("Different outcome at identical roles")
            if r["joint"] > oracle["joint"] or r["full_rule"] > oracle["full_rule"]:
                raise ValueError("Recovery beyond fixed estimator ceiling")
    return counts


def run(root):
    paths = [
        (root / d, s)
        for d, s in (
            ("masked_seam_grade", "grade_masked_seams"),
            ("masked_seam_audit", "audit_masked_seams"),
            ("fixed_reader_limit", "fixed_reader_limit"),
        )
    ]
    records = [(p, inputs(p, "all", s)[1]) for p, s in paths]
    total = Counter()
    for i in range(1, 501):
        total.update(check(*(checked(p, f, i) for p, f in records)))
    for arm in ARMS:
        print(arm, {k: total[arm, k] for k in ALL})
    print("role-perfect scores reproduced", sum(total.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
