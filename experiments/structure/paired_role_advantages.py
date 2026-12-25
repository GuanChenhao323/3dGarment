"""Distinguish identifying a pair from correctly decoding both individual programs."""

import argparse
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from experiments.structure import grade_paired_roles as grade
from experiments.structure import plan_matched_exchange as exchange

old = grade.old
model = grade.model
SPEC = Path("docs/paired-role-advantages.md")
STUDY = "paired_role_advantages"
STAGES = ("assignment", "individual", "disputed", "complete")
FIXED = {
    exchange.STUDY: "0fbb8bb76dcd8ff0dbaa7d21a038b1bb469cb32b739b7d304ac53a2d093ee927",
    grade.base.pred.STUDY: grade.pred.ARCHIVE,
}


def command(codes):
    return [0 if not z else 1 + z[1] for z in codes]


def roles(t, n):
    if t is None:
        return None
    y = [0] * n
    for i, side, _, _ in t:
        if y[i] or side not in (0, 1):
            raise ValueError("Invalid target")
        y[i] = 1 + side
    return y


def pair(a, b, x, y):
    if len(a) != len(b) or len(x) != len(y) or len(x) != len(a):
        raise ValueError("Unequal streams")
    d = [i for i in range(len(a)) if a[i] != b[i]]
    if not d:
        raise ValueError("No dispute")
    u = math.fsum(x[i][a[i]] - x[i][b[i]] for i in d) / len(d)
    v = math.fsum(y[i][b[i]] - y[i][a[i]] for i in d) / len(d)

    def passes(i):
        return a[i] == x[i].index(max(x[i])) and b[i] == y[i].index(max(y[i]))

    both = u > 0 and v > 0
    disputed = both and all(passes(i) for i in d)
    full = all(passes(i) for i in range(len(a)))
    return {
        "u": u,
        "v": v,
        "assignment": int(u + v > 0),
        "individual": int(both),
        "disputed": int(disputed),
        "complete": int(full and disputed),
        "tie": int(full and not disputed),
    }


def unpack(items, sig):
    row, base, draw, scored = items
    if (
        scored["input"][3:] != [sig[1], sig[2], sig[0]]
        or draw["input"] != sig[1]
        or row["input"][1] != sig[1]
        or scored["key"] != row["sources"][0]
    ):
        raise ValueError("Unpaired data")
    logits = {
        "original": [[math.log(p) for p in t] for t in base["p"]],
        **draw["scores"],
    }
    target = roles(row["target"], len(base["p"]))
    for k in grade.ARMS:
        top = [z.index(max(z)) for z in logits[k]]
        if (
            top != command(draw["decisions"][k])
            or int(top == target) != scored["scores"][k]["sides"]
        ):
            raise ValueError("Changed directed score")
    return {
        "rank": row["rank"],
        "input": sig,
        "sources": row["sources"],
        "target": target,
        "logits": logits,
    }


def record(r, rows):
    out = {k: r[k] for k in ("rank", "input", "sources")}
    pairs = []
    same = incompatible = 0
    for j in r["sources"]:
        if j <= r["rank"]:
            continue
        s = rows[j - 1]
        if s["sources"] != r["sources"] or s["rank"] != j:
            raise ValueError("Changed stream group")
        a, b = r["target"], s["target"]
        if a is None or b is None:
            incompatible += 1
        elif a == b:
            same += 1
        else:
            pairs.append(
                {
                    "peer": j,
                    "scores": {
                        k: pair(a, b, r["logits"][k], s["logits"][k])
                        for k in grade.ARMS
                    },
                }
            )
    return {**out, "same": same, "incompatible": incompatible, "pairs": pairs}


def metric(pairs, k, f):
    return Fraction(sum(r[k][f] for r in pairs), len(pairs))


def bottleneck(rates):
    losses = [a - b for a, b in zip([1, *rates[:-1]], rates, strict=True)]
    if min(losses) < 0:
        raise ValueError("Inverted stage")
    return STAGES[losses.index(max(losses))]


def tables(rows):
    grouped = defaultdict(list)
    for r in rows:
        for p in r["pairs"]:
            grouped[r["sources"][0]].append(p["scores"])
    blocks = list(grouped.values())
    m = len(blocks)
    pooled = [p for g in blocks for p in g]
    n = len(pooled)
    same = sum(r["same"] for r in rows)
    missing = sum(r["incompatible"] for r in rows)
    if m != 20 or same + missing + n != 617:
        raise ValueError("Pair support drift")
    weights = np.random.default_rng(1212).multinomial(m, np.full(m, 1 / m), size=10000)
    totals = []
    effects = []
    levels = []
    for k in grade.ARMS:
        z = {
            "arm": k,
            "plans": m,
            "pairs": n,
            "same": same,
            "missing": missing,
            "tie": sum(p[k]["tie"] for p in pooled),
        }
        for f in STAGES:
            means = [metric(g, k, f) for g in blocks]
            avg = sum(means) / m
            z[f] = sum(p[k][f] for p in pooled)
            z[f + "_ppm"] = round(avg * 1000000)
            if k != "paired":
                continue
            levels.append(avg)
            for control in ("independent", "original"):
                diffs = np.array(
                    [
                        float(a - metric(g, control, f))
                        for a, g in zip(means, blocks, strict=True)
                    ]
                )
                lo, hi = np.quantile(weights @ diffs / m, [0.025, 0.975])
                effects.append(
                    {
                        "control": control,
                        "stage": f,
                        "gain": sum(p[k][f] > p[control][f] for p in pooled),
                        "loss": sum(p[k][f] < p[control][f] for p in pooled),
                        "delta_ppm": round(float(diffs.mean()) * 1e6),
                        "lo": round(float(lo) * 1e6),
                        "hi": round(float(hi) * 1e6),
                    }
                )
        totals.append(z)
    return {
        "paired_role_steps.csv": totals,
        "paired_role_steps_pairs.csv": effects,
        "paired_role_drop.csv": [{"stage": bottleneck(levels)}],
    }


def run(root, prediction, grading, published):
    old.private(root)
    archives = {**FIXED, grade.pred.STUDY: prediction, grade.STUDY: grading}
    arc = [(root / k, old.bind(root / k, h)) for k, h in archives.items()]
    tag = old.read(root / grade.STUDY / "protocol.json")
    if tag["code"] != old.digest(Path(grade.__file__)) or any(
        tag["archives"][k] != v for k, v in archives.items() if k != grade.STUDY
    ):
        raise ValueError("Grade drift")
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "archives": archives,
        "spec": old.digest(SPEC),
        "modules": [
            old.digest(Path(m.__file__)) for m in (grade, model, old, exchange)
        ],
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    rows = []
    for i in range(1, 501):
        sig = [f[f"case_{i:03d}.json"] for _, f in arc]
        rows.append(unpack([old.checked(p, f, i) for p, f in arc], sig))
    for part, n in (("first", 8), ("all", 500)):
        data = [record(r, rows) for r in rows[:n]]
        model.save(out, part, data, published, tables(data) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("prediction")
    cli.add_argument("grading")
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
