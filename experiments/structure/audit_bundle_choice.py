"""Break down the trade between numerical agreement and recovering the right operation."""

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from audit_realized_graphs import named
from compare_visible_repairs import pair
from predict_stitch_program import digest
from score_rule_recovery import agreement, expected
from score_stitch_program import reference

from experiments.structure import predict_bundle_choice as pred
from experiments.structure.audit_height_overlap import rows

SOURCES = {
    "height_draw": pred.limit.ARCHIVES["height_draw"],
    pred.STUDY: "86f58781f5f5456ccbc7f87aaa33aef2c4d13d29cbf1432b9efb6024681c34e6",
    "grade_bundle_choice": "034249f545a9ed729511a647f893e50e0a66f23862fb47fcde794baf1ca6c1f1",
}
KEYS = (
    "match",
    "seam_equal",
    "ease",
    "gather",
    "kind",
    "side",
    "three",
    "gain",
    "loss",
)


def one(edge, rule, target):
    a, b, _ = edge
    if rule:
        k, j, r = rule
        op = [k, (a, b)[j], (b, a)[j], r]
    else:
        op = ["seam_equal", a, b]
    kind, donor, v, length = target
    t = agreement(kind, v, length, op, donor)
    return Counter(
        {"match": 1, op[0]: 1, **{m: t.get(m, 0) for m in ("kind", "side", "three")}}
    )


def audit(root, paired, refs):
    archive = [rows(root, k, h) for k, h in SOURCES.items()]
    population = pred.src.old.cohort(paired, refs)
    total = defaultdict(Counter)
    refsha = digest(refs)
    for (a, ha, _), (b, hb, _), (c, _, spec), ref in zip(
        *archive, population, strict=True
    ):
        if (
            spec["refs"] != refsha
            or c["input"][pred.STUDY] != hb
            or b["input"]["height_draw"] != ha
            or c["input"]["height_draw"] != ha
        ):
            raise ValueError("Different drafts")
        truth = expected(*reference(ref))
        plan = a["plans"]["height"]
        edges = named(plan)[1] if "actions" in plan else []
        for arm in ("height", "fixed", "joint"):
            check = Counter()
            for edge, rule, base in zip(
                edges, b["rules"][arm], b["rules"]["height"], strict=True
            ):
                link = pair(*edge[:2])
                if link not in truth:
                    continue
                t = truth[link]
                tag = t[0]
                if tag == "gather":
                    tag = "minimum" if abs(t[2] - 1.1) <= 1e-6 else "larger"
                z = one(edge, rule, t)
                prev = one(edge, base, t)
                z["gain"] = int(z["three"] > prev["three"])
                z["loss"] = int(z["three"] < prev["three"])
                check.update(z)
                for g in ("all", "novel", "unseen"):
                    if g == "all" or c[g]:
                        total[g, tag, arm].update(z)
            if any(
                check[m] != c["outputs"][arm][m]
                for m in ("match", "kind", "side", "three")
            ):
                raise ValueError("Unreproduced grade")
    for (g, tag, arm), d in sorted(total.items()):
        yield {"group": g, "reference": tag, "arm": arm, **{k: d[k] for k in KEYS}}


if __name__ == "__main__":
    data = list(audit(*map(Path, sys.argv[1:])))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
