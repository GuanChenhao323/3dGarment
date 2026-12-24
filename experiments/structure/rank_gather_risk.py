"""Test address rankings from untouched free vectors and frozen role probabilities."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from compare_visible_repairs import pair
from minimum_seam_radius import individual
from ordered_maps import alternatives
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_reach import floor_error
from witness_obstructions import minimum_counts

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model
from experiments.structure import grade_ease_veto as prev
from sewable.gen.stitch_program import compact

SPEC = Path("docs/gather-risk-ranking.md")
STUDY = "rank_gather_risk"
BLIND = {k: prev.ARCHIVES[k] for k in (prev.pred.STUDY, "draw")}
GRADE = {
    "typed_construction_grade": model.BASE,
    "image_closure/drawings": "fc18b342b683282c67224caef003c6d9eb7d8f14bd00969155cfa68232aa9ce5",
    "audit_gather_locations": "31c0b9f76b2024e6b9a46f5ea38386d6c8efa2947f35188825b1fd7927dc6c8b",
}
KEYS = ("weak", "interval", "geometry", "joint")
BUDGETS = (5, 10, 20)
FIELDS = ("false", "benefit", "nonmodal", "net")
STATS = tuple(f + "_" + k for f in FIELDS for k in ("low", "high"))


def gap(sizes, code):
    _, j, r = code
    d, b = sizes[j], sizes[1 - j]
    if not (j in (0, 1) and min(d, b) >= 0 and math.isfinite(d + b) and 1.1 <= r <= 3):
        raise ValueError("Invalid lengths or ratio")
    return abs(d - r * b) / math.hypot(1, r) - abs(d - b) / math.sqrt(2)


def signals(dec, raw):
    r = raw["drawings"][raw["owners"]["joint"]]
    f = r["free"]
    if dec["base"] != r["entries"]["separate"]["rules"] or f["before"] != f["goal"]:
        raise ValueError("Changed proposal stream")
    values = []
    for j, (c, p, q, size) in enumerate(
        zip(dec["base"], dec["probs"], dec["posterior"], f["before"], strict=True)
    ):
        if c:
            if c[1] + 1 != p.index(max(p)):
                raise ValueError("Wrong direction")
            values.append(
                {
                    "pos": j,
                    "weak": 1 - p[c[1] + 1],
                    "interval": sum(q[:3]),
                    "geometry": gap(size, c),
                }
            )
    return values


def rankings(rows):
    values = {(r["rank"], v["pos"]): v for r in rows for v in r["signals"]}
    n = len(values)
    order = {k: sorted(values, key=lambda x: (-values[x][k], x)) for k in KEYS[:-1]}
    loss = Counter()
    for k in ("geometry", "interval"):
        loss.update({x: j for j, x in enumerate(order[k])})
    order["joint"] = sorted(values, key=lambda x: (loss[x], x))
    return {
        f"{k}_{b}": set(seq[: n * b // 100])
        for k, seq in order.items()
        for b in BUDGETS
    }


def risks(drawings, truth, target, selected, prior):
    pred, equal = [drawings[k]["geometry"] for k in ("predicted", "equal")]
    graph = old.structure(pred)
    if graph != old.structure(equal):
        raise ValueError("Changed connections")
    blocks = alternatives(graph, target)
    addr = {u for a, b, _ in graph[1] for u in (a, b)}
    ranges = []
    for obj in (pred, equal):
        p = parse_output(compact(obj), "geometry")[0]
        ranges.append({u: individual(p.edge(u), 10.0)[0] for u in addr})
    links = [(tuple(a), tuple(b)) for a, b, _ in pred["stitches"]]

    def local(m):
        events = {}
        for j, (a, b) in enumerate(links):
            if a not in m:
                continue
            k, donor, v, _ = truth[pair(m[a], m[b])]
            if m[b] == donor:
                a, b = b, a
            if m[a] != donor:
                raise ValueError("Wrong donor")
            x, y = [
                int(floor_error([k, a, b, v], r[a], r[b]) > 3.000001) for r in ranges
            ]
            false = int(k != "gather" and x and not y)
            benefit = int(k == "gather" and y and not x)
            events[j] = (
                false,
                benefit,
                int(k == "gather" and abs(v - 1.1) > 1e-6),
                false - benefit,
            )
        half = len(m) // 2
        return [
            half + sign * sum(events[t][j] for t in chosen if t in events)
            for chosen in selected.values()
            for j in range(4)
            for sign in (1, -1)
        ]

    vec = iter(minimum_counts(blocks, local))
    n = len(truth)
    result = {
        k: dict(
            zip(
                STATS,
                [v for _ in FIELDS for v in (next(vec) - n, n - next(vec))],
                strict=True,
            )
        )
        for k in selected
    }
    for f, k, v in (("false", "non_gather", "new"), ("benefit", "gather", "rescued")):
        if [result["all"][f + "_" + side] for side in ("low", "high")] != prior[
            "results"
        ][k]["direct"][v]:
            raise ValueError("Changed location evidence")
    return result


def grade(x, inputs, ref, orders):
    control, draw, prior = inputs
    if draw["rank"] != x["rank"] or prior["rank"] != x["rank"]:
        raise ValueError("Wrong rank")
    trace = control["proof"]["separate"]["initial"]["correspondence"]
    truth = expected(*reference(ref))
    positions = {v["pos"] for v in x["signals"]}
    selected = {
        "all": sorted(positions),
        **{
            k: sorted(j for j in positions if (x["rank"], j) in v)
            for k, v in orders.items()
        },
    }
    result = {k: dict.fromkeys(STATS, 0) for k in selected}
    if prior["eligible"] and positions:
        result = risks(
            draw["drawings"],
            truth,
            old.structure(json.loads(ref["geometry_text"])),
            selected,
            prior,
        )
    for k, seq in selected.items():
        cnt = Counter(prev.label(trace[j], truth) for j in seq)
        result[k].update({m: cnt[m] for m in prev.ROLES})
        result[k]["selected"] = len(seq)
    return {"eligible": prior["eligible"], "results": result}


def decision(d, k):
    v = d[k + "_10"]
    return int(
        v["net_low"] > max(0, d["weak_10"]["net_high"], d["interval_10"]["net_high"])
        and v["nonmodal_high"] <= d["weak_10"]["nonmodal_high"]
    )


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Different population")
    d = {}
    for k in rows[0]["results"]:
        xs = [r["results"][k] for r in rows]
        d[k] = {name: sum(x[name] for x in xs) for name in xs[0]}
        if sum(d[k][m] for m in prev.ROLES) != d[k]["selected"]:
            raise ValueError("Missing matches")
    return {
        "gather_risk_ranks.csv": [{"policy": k, **v} for k, v in d.items()],
        "gather_risk_gate.csv": [
            {"arm": k, "advance": decision(d, k)} for k in KEYS[2:]
        ],
    }


def run(root, paired, refs, published):
    old.private(root)
    out = root / STUDY
    pred = out / "features"
    blind = [(root / k, old.bind(root / k, h)) for k, h in BLIND.items()]
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": BLIND,
    }
    for path in (out, pred):
        meta = (
            stamp
            if path == pred
            else {
                **stamp,
                "grade": GRADE,
                "refs": old.digest(refs),
                "paired": old.digest(paired / "paired.json"),
                "helpers": model.signature(
                    (
                        "ordered_maps",
                        "minimum_seam_radius",
                        "seam_reach",
                        "witness_obstructions",
                    )
                ),
            }
        )
        if not published:
            path.mkdir(exist_ok=True)
            old.record_json(path / "protocol.json", meta)
        if old.read(path / "protocol.json") != meta:
            raise ValueError("Stale protocol")
    for part, n in (("first", 8), ("all", 500)):
        xs = []
        for i in range(1, n + 1):
            dec, raw = [old.checked(p, f, i) for p, f in blind]
            sig = [f[f"case_{i:03d}.json"] for _, f in blind]
            if dec["input"][1] != sig[1]:
                raise ValueError("Wrong control")
            xs.append({"rank": i, "input": sig, "signals": signals(dec, raw)})
        model.save(pred, part, xs, published)
    orders = rankings(xs)
    frozen = {k: sorted(v) for k, v in orders.items()}
    file = out / "order.json"
    if not published:
        old.record_json(file, frozen)
    if old.read(file) != json.loads(compact(frozen)):
        raise ValueError("Wrong ranking")
    truth = old.cohort(paired, refs)
    archives = [(root / k, old.bind(root / k, h)) for k, h in GRADE.items()]
    idx = old.read(pred / "all/done.json")["files"]
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            x = old.checked(pred, idx, i)
            inputs = [old.checked(p, f, i) for p, f in archives]
            sig = [f[f"case_{i:03d}.json"] for _, f in archives]
            z = grade(x, inputs, truth[i - 1], orders)
            rows.append(
                {
                    "rank": i,
                    "input": sig,
                    "feature": idx[f"case_{i:03d}.json"],
                    "order": old.digest(file),
                    **z,
                }
            )
            if i % 100 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
