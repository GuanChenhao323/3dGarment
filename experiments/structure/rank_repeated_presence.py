"""Retrospective retrieval of wholly missed groups on sealed Height predictions."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from predict_stitch_program import digest, read

from experiments.structure import grade_repeated_presence as grade

pred = grade.pred
REPORT = Path("reports/repeated_presence_ranks.csv")


def rank(groups, keys, pick, odds, panel):
    scores = {}
    for i, g in enumerate(groups):
        p = [j for j in g if len(keys[j]) == 1]
        if len(p) < 2 or any(pick[j] for j in p):
            continue
        idx = p if panel else g
        scores[i] = sum(odds[j] for j in idx) / len(idx)
    return sorted(scores, key=lambda i: (-scores[i], i))


def find(order, events):
    targets = {j for j, _, _ in events}
    if len(targets) != len(events) or not targets.issubset(order):
        raise ValueError("Missing candidate")
    return [i + 1 for i, k in enumerate(order) if k in targets]


def table(rows):
    out = []
    for g in ("all", "unseen", "novel", "missing"):
        sub = [r for r in rows if g == "all" or r[0][g]]
        for method in ("all_slots", "panels", "shift_all_slots", "shift_panels"):
            a = [(z, orders[method]) for z, orders, _ in sub]
            hits = [(z, v) for z, v in a if v]
            ranks = [v for _, ls in hits for v in ls]
            out.append(
                {
                    "group": g,
                    "method": method,
                    "n": len(a),
                    "candidates": sum(len(order) for _, _, order in sub),
                    "cases": len(hits),
                    "graph_ok": sum(
                        z["scores"]["height"]["incidence"] for z, _ in hits
                    ),
                    "events": len(ranks),
                    "top1": ranks.count(1),
                    "top3": sum(v <= 3 for v in ranks),
                    "all_in_three": sum(max(v) <= 3 for _, v in hits),
                    "graph_miss_top1": sum(
                        int(1 in v and not z["scores"]["height"]["incidence"])
                        for z, v in hits
                    ),
                    "rank_sum": sum(ranks),
                }
            )
    return out


def run(root, receipt, full, published):
    store = pred.store.old
    store.private(root)
    path = root / grade.STUDY
    sealed = store.bind(path, receipt)
    cfg = read(path / "protocol.json")
    source = root / pred.STUDY
    draws = store.bind(source, cfg["archives"][pred.STUDY])
    old = root / pred.base.STUDY
    height = store.bind(old, cfg["archives"][pred.base.STUDY])
    spec = read(source / "protocol.json")
    if (
        digest(Path(grade.__file__)) != cfg["code"]
        or digest(Path(pred.__file__)) != spec["code"]
        or spec["spec"] != digest(pred.SPEC)
    ):
        raise ValueError("Different sources")
    rows = []
    for i in range(1, 501 if full else 9):
        z = store.checked(path, sealed, i)
        a = store.checked(source, draws, i)
        b = store.checked(source, draws, i % 500 + 1)
        h = store.checked(old, height, i)["plans"]["height"]
        name = f"case_{i:03d}.json"
        if (
            z["input"][pred.STUDY] != draws[name]
            or z["input"][pred.base.STUDY] != height[name]
            or a["input"][pred.base.STUDY] != height[name]
            or z["scores"]["height"]["ref_split"]
        ):
            raise ValueError("Unpaired inputs or split target")
        orders = {}
        for label, d in (("", a), ("shift_", b)):
            for k in ("panels", "all_slots"):
                order = rank(
                    spec["groups"], spec["keys"], h["picks"], d["odds"], k == "panels"
                )
                orders[label + k] = find(order, z["events"]["height"])
        rows.append((z, orders, order))
    output = render(table(rows))
    if published and full and REPORT.read_bytes() != output:
        raise ValueError("Ranking drift")
    print(output.decode("ascii"), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("receipt")
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
