"""Locate the first failed structure or gather check per design on Joint first."""

import argparse
from itertools import pairwise
from pathlib import Path

from experiments.structure import count_vote as count
from experiments.structure import donor_transition as roles

old = count.old
model = count.model
exchange = roles.cross
sep = exchange.sep
STUDY = "joint_attrition"
STAGES = ("stitches", "both", "graph", "sewn", "count", "sites", "sides", "amounts")
READERS = ("original", "ce")
SOURCES = {
    count.GRADE: "b595335905c49b1344ecdb77b8ea132199595e380c44368036cf090403c86e03",
    count.PRED: "6de7662280b7d465ad324955ca53c3fd63e8ad7cea03fd22d047f6fdf3dd8cba",
    roles.grade.STUDY: roles.ARCHIVES[roles.grade.STUDY],
    exchange.STUDY: roles.ARCHIVES[exchange.STUDY],
    sep.STUDY: exchange.ARCHIVES[sep.STUDY],
}


def failures(stage):
    seq = [stage[k] for k in STAGES]
    if any(v not in (0, 1) for v in seq) or any(a < b for a, b in pairwise(seq)):
        raise ValueError("Non-nested checks")
    return next((k for k in STAGES if not stage[k]), "pass")


def evaluate(items, sig):
    order, pick, grade, ex, demand = items
    if (
        order["input"][0] != sig[1]
        or pick["input"][3] != ex["input"][0]
        or grade["input"][-1] != sig[3]
        or ex["input"][4] != sig[4]
        or grade["input"][1:3] != ex["input"][2:4]
    ):
        raise ValueError("Changed image or plan")
    first = order["arms"]["first"]
    if (
        len({first["sewn"], ex["order"], grade["order"], demand["order"]}) != 1
        or any(order[k] != grade[k] or ex[k] != grade[k] for k in ("unseen", "novel"))
        or order["novel"] > order["unseen"]
    ):
        raise ValueError("Inconsistent support")
    group = demand["group"]
    if group not in ("none", "separated", "equality_only") or bool(
        grade["separated"]
    ) != (group == "separated"):
        raise ValueError("Different target class")
    if first["sewn"] and (
        bool(ex["target"]) != (group != "none")
        or sep.demand([(a[2], a[3]) for a in ex["target"]]) != group
    ):
        raise ValueError("Changed amounts")
    if any(
        grade["scores"]["original"][k] != demand[k]
        for k in ("sites", "sides", "amounts")
    ):
        raise ValueError("Changed baseline")
    family = "novel" if order["novel"] else "contour" if order["unseen"] else "seen"
    return {
        "family": family,
        "demand": group,
        "failure": {k: failures({**first, **grade["scores"][k]}) for k in READERS},
    }


def tables(rows):
    out = []
    for f in ("all", "seen", "contour", "novel"):
        for g in ("all", "none", "equality_only", "separated"):
            seq = [
                r
                for r in rows
                if f in ("all", r["family"]) and g in ("all", r["demand"])
            ]
            for k in READERS:
                out.append(
                    {
                        "family": f,
                        "demand": g,
                        "reader": k,
                        "n": len(seq),
                        **{
                            s: sum(r["failure"][k] == s for r in seq)
                            for s in (*STAGES, "pass")
                        },
                    }
                )
    return {"joint_attrition.csv": out}


def run(root, published):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in SOURCES.items()]
    stamp = {
        "code": old.digest(Path(__file__)),
        "archives": SOURCES,
        "modules": [
            old.digest(Path(m.__file__))
            for m in (count, roles, exchange, sep, model, old)
        ],
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Source drift")
    rows = []
    for i in range(1, 501):
        sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
        items = [old.checked(p, idx, i) for p, idx in arc]
        if any(r["rank"] != i for r in items):
            raise ValueError("Rank drift")
        rows.append({"rank": i, "input": sig, **evaluate(items, sig)})
        if i == 8:
            model.save(out, "first", rows, published)
    model.save(out, "all", rows, published, tables(rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
