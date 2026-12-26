"""Partition named command changes on frozen plans, keeping slot renaming separate."""

import csv
import sys
from collections import Counter
from pathlib import Path

from experiments.structure.audit_height_overlap import CONTROLS, rows

SOURCES = {
    "height_draw": "e4a19b6a382c77c54efde20bc9661718a384cc99b84e62bc4d29fe5a11145fab",
    "supervision_draw": "5617c4381745c18da65389752a8eb4e4ef815b1d15c4d2ecb3bead3999830676",
    "supervision_grade": "cfef3f9ae65dd3b602b6fee517e3cf5d144bfe69f475a27f4f7e3980690c4fde",
}
PARTS = ("identical", "command", "renamed", "plan", "failure")
KEYS = (
    "n",
    "height_complete",
    "other_complete",
    "height_named",
    "other_named",
    "gain",
    "loss",
    "height_hits",
    "other_hits",
    "height_match",
    "other_match",
    "common_n",
    "common_hits",
    "other_common_hits",
    "common_match",
)


def partition(p, q):
    if not p.get("actions") or not q.get("actions"):
        return "failure"
    if p["actions"] != q["actions"]:
        return "plan"
    if p["stitches"] != q["stitches"]:
        raise ValueError("Address drift")
    if p["slots"] != q["slots"]:
        return "renamed"
    return "identical" if p["operations"] == q["operations"] else "command"


def count(r, x, y, kind):
    if kind in ("identical", "command") and any(
        x[k] != y[k] for k in ("match", "complete", "target", "pred")
    ):
        raise ValueError("Matching drift")
    if kind == "identical" and any(x[k] != y[k] for k in ("hits", "named")):
        raise ValueError("Same named program graded differently")
    r.update(
        n=1,
        height_complete=x["complete"],
        other_complete=y["complete"],
        height_named=x["named"],
        other_named=y["named"],
        gain=int(x["named"] > y["named"]),
        loss=int(x["named"] < y["named"]),
        height_hits=x["hits"],
        other_hits=y["hits"],
        height_match=x["match"],
        other_match=y["match"],
    )
    if x["complete"] and y["complete"]:
        if x["match"] != y["match"]:
            raise ValueError("Two complete lists have different sizes")
        r.update(
            common_n=1,
            common_hits=x["hits"],
            other_common_hits=y["hits"],
            common_match=x["match"],
        )


def audit(root):
    banks = [rows(root, k, s) for k, s in SOURCES.items()]
    support = {"all": 500, "unseen": 111, "novel": 42}
    totals = {
        (g, k, d): Counter(dict.fromkeys(KEYS, 0))
        for g in support
        for k in ("lookup", *CONTROLS)
        for d in PARTS
    }
    for (a, ha, _), (b, hb, _), (c, _, _) in zip(*banks, strict=True):
        if (
            b["input"] != ha
            or c["input"][:2] != [hb, ha]
            or set(b["plans"]) != set(CONTROLS)
        ):
            raise ValueError("Different plans")
        p = a["plans"]["height"]
        x = c["outputs"]["height"]
        mode = {**p, "operations": p.get("mode")}
        lookup = {**x, "named": x["mode_named"], "hits": x["mode_hits"]}
        for k, q in {"lookup": mode, **b["plans"]}.items():
            y = lookup if k == "lookup" else c["outputs"][k]
            kind = partition(p, q)
            for g in support:
                if g == "all" or c[g]:
                    count(totals[g, k, kind], x, y, kind)
    for g, n in support.items():
        for k in ("lookup", *CONTROLS):
            if sum(totals[g, k, d]["n"] for d in PARTS) != n:
                raise ValueError("Coverage")
    for (g, k, d), v in totals.items():
        yield {"group": g, "control": k, "change": d, **v}


if __name__ == "__main__":
    results = list(audit(Path(sys.argv[1])))
    writer = csv.DictWriter(
        sys.stdout, fieldnames=list(results[0]), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(results)
