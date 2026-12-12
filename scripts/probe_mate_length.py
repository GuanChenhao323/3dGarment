"""Can a directed seam program predict a later panel's edge length from an earlier one?"""

import argparse
import csv
import json
import math
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import NamedTuple

import numpy as np
from predict_stitch_program import digest, read, record_json

from sewable.gen.schema import _decode_edge
from sewable.gen.stitch_program import expand
from sewable.gen.train import target_of

METHODS = ("copy", "direct", "inferred", "typed", "declared")
K = 31


class Prefix(NamedTuple):
    first: str
    second: str
    i: int
    j: int
    n: int
    m: int
    flip: int
    shape: str
    length: float


class Answer(NamedTuple):
    length: float
    kind: str
    first_long: bool
    factor: float


def curve(panel, i):
    verts = panel["verts"]
    if len(verts) != len(panel["edges"]) or "ep" in panel:
        raise ValueError("Expected cyclic boundary")
    return _decode_edge(
        panel["edges"][i],
        np.asarray(verts[i], float),
        np.asarray(verts[(i + 1) % len(verts)], float),
    )


def observations(obj):
    panels = {x["name"]: x for x in obj["panels"]}
    rank = {x: i for i, x in enumerate(panels)}
    ops = expand({k: v for k, v in obj.items() if k != "relations"}, obj["relations"])
    for (a, b, f), op in zip(obj["stitches"], ops, strict=True):
        if rank[a[0]] == rank[b[0]]:
            continue
        if rank[a[0]] > rank[b[0]]:
            a, b = b, a
        x, i = a
        y, j = b
        s = curve(panels[x], i)
        length = float(s.length())
        if not math.isfinite(length) or length < 0:
            raise ValueError("Unusable anchor")
        prefix = Prefix(
            x,
            y,
            i,
            j,
            len(panels[x]["edges"]),
            len(panels[y]["edges"]),
            f,
            s.kind,
            length,
        )
        # Only the labels below see the second shape or the reference relation.
        target = float(curve(panels[y], j).length())
        if not math.isfinite(target) or target < 0:
            raise ValueError("Unusable target")
        yield prefix, Answer(
            target,
            op[0],
            op[0] != "seam_equal" and op[1] == a,
            op[3] if len(op) > 3 else 1.0,
        )


def keys(x):
    return (x[:-1], x[:4], x[:2])


def fit(rows, stats=None):
    table = defaultdict(list)
    for obj in rows:
        for x, y in observations(obj):
            if stats is not None:
                stats["cross_panel"] += 1
                stats["zero_anchor"] += int(x.length == 0)
                stats["zero_target"] += int(y.length == 0)
            if x.length == 0:
                continue  # A ratio cannot be learned. Apply the same mask to both predictors.
            # Training outputs are second/first length ratios and directed rule labels.
            item = (x.length, y._replace(length=y.length / x.length))
            for key in keys(x):
                table[key].append(item)
    for v in table.values():
        v.sort(key=lambda item: item[0])
    return table


def neighbors(table, x):
    for level, k in enumerate(keys(x)):
        v = table.get(k)
        if v:
            mid = bisect_left(v, x.length, key=lambda t: t[0])
            nearby = v[max(0, mid - K) : mid + K]
            return level, [
                y for _, y in sorted(nearby, key=lambda t: abs(t[0] - x.length))[:K]
            ]
    return 3, []


def execute(length, kind, first_long, factor):
    # Ease specifies an interval. Use the midpoint in long/short ratio.
    ratio = {"gather": factor, "ease": 1 + factor / 2, "seam_equal": 1.0}[kind]
    return length / ratio if first_long else length * ratio


def estimate(rows, cat):
    values = [y.factor for y in rows if (y.kind, y.first_long) == cat]
    if not values:
        return None
    return median(values)


def predict(table, x):
    """The two learned predictions use identical neighborhoods and no reference labels."""
    level, rows = neighbors(table, x)
    cats = Counter((y.kind, y.first_long) for y in rows)
    cat = min(cats, key=lambda c: (-cats[c], c)) if rows else ("seam_equal", False)
    direct = x.length * median(y.length for y in rows) if rows else x.length
    inferred = execute(x.length, *cat, estimate(rows, cat) if rows else 1.0)
    return {"copy": x.length, "direct": direct, "inferred": inferred}, level, cat, rows


def score(table, x, y):
    pred, level, guess, rows = predict(table, x)
    cat = (y.kind, y.first_long)
    amount = estimate(rows, cat)
    pred["typed"] = (
        execute(x.length, *cat, amount) if amount is not None else pred["direct"]
    )
    pred["declared"] = execute(x.length, *cat, y.factor)
    result = {
        "n": 1,
        "zero_anchor": int(x.length == 0),
        "zero_target": int(y.length == 0),
        "typed_supported": int(amount is not None),
        "inferred_category": int(cat == guess),
        **{"level" + str(i): int(level == i) for i in range(4)},
    }
    for method, value in pred.items():
        error = abs(value - y.length)
        result[method + "_hit"] = int(error <= 3)
        result[method + "_mae"] = error
        result[method + "_large"] = int(error > 20)
    return result


def evaluate(table, obj):
    stats = defaultdict(Counter)
    for x, y in observations(obj):
        result = score(table, x, y)
        for key in ("all", y.kind):
            stats[key].update(result)
    return stats


def run(paired, out, *, evaluator=evaluate, implementation=__file__, trainer=fit):
    cfg = read(paired / "paired.json")
    paths = {s: paired / ("program." + s + ".jsonl") for s in ("train", "val")}
    for s, path in paths.items():
        if digest(path) != cfg[s]["program"]["sha256"]:
            raise ValueError("Supervision changed")
    support = Path("reports/stitch_validation_support_500.csv")
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "protocol.json",
        {
            "script": digest(Path(__file__)),
            "predictor": digest(Path(implementation)),
            "inputs": digest(paired / "paired.json"),
            "support": None if cfg["smoke"] else digest(support),
            "neighbors": K,
            "geometry": digest(Path("sewable/gen/schema.py")),
        },
    )
    ids = set()

    def source(s):
        with paths[s].open() as stream:
            for i, r in enumerate(map(json.loads, stream), 1):
                if r["split"] != s or r["design_id"] in ids:
                    raise ValueError("Repeated design or split error")
                ids.add(r["design_id"])
                if i % 1000 == 0:
                    print(s, i, flush=True)
                yield json.loads(target_of(r))
        if i != cfg["sizes"][s]:
            raise ValueError("Missing designs")

    stats = Counter()
    table = trainer(source("train"), stats)
    record_json(out / "training.json", dict(stats))
    print(stats, flush=True)
    if cfg["smoke"]:
        labels = [{"rank": i, "exact": -1} for i in range(1, cfg["sizes"]["val"] + 1)]
    else:
        with support.open() as f:
            labels = list(csv.DictReader(f))
    results = []
    for i, (obj, row) in enumerate(zip(source("val"), labels, strict=True), 1):
        if i != int(row["rank"]):
            raise ValueError("Wrong support order")
        groups = evaluator(table, obj)
        for name in ("all", "seam_equal", "ease", "gather"):
            results.append(
                {
                    "rank": i,
                    "seen": int(row["exact"]),
                    "kind": name,
                    "stitches": len(obj["stitches"]),
                    **groups[name],
                }
            )
    fields = list(results[0])
    if "n" not in fields:
        fields = list(next(r for r in results if "n" in r))
    with (out / "results.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval=0, lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    print(
        "designs",
        len(labels),
        "groups",
        len(results),
        "eligible",
        sum(x.get("n", 0) for x in results if x["kind"] == "all"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paired", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
