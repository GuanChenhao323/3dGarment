"""Replay ratios in NumPy and bound one common multiplicative correction per design."""

import argparse
import math
from pathlib import Path

import numpy as np

from experiments.structure import grade_amount_interval as grade

old = grade.old
model = grade.model
pred = grade.pred
STUDY = "check_amount_interval"


def replay(params, x, n):
    v = np.array(x[:n], dtype=float)
    h = np.r_[np.log(v), x[6:]]
    a = params["net.0.weight"] @ h + params["net.0.bias"]
    b = params["net.2.weight"] @ (a / (1 + np.exp(-a))) + params["net.2.bias"]
    w = np.exp(b - np.max(b))
    return float(v @ w / w.sum())


def reconstruct(params, free, p, c, t):
    j, d = t["stitch"], t["side"]
    if any((b["stitch"], b["side"], b["n"]) != (j, d, p["n"]) for b in (c, p)):
        raise ValueError("Address drift")
    q = p["values"]
    a, b = free["before"][j]
    if d:
        a, b = b, a
    x = [
        q["original"],
        1.1,
        q["lookup"],
        q["geometry"],
        c["values"]["image"],
        q["image"],
        math.asinh(a / 120),
        math.asinh(b / 120),
        p["n"] / 64,
    ]
    out = {"original": x[0], "uniform": math.fsum(x[:6]) / 6}
    for k, ps in params.items():
        out[k] = replay(ps, x, int(k[-1]))
    if set(out) != set(t["values"]) or any(
        not (abs(u - t["values"][k]) < 1e-12) for k, u in out.items()
    ):
        raise ValueError("Prediction did not replay")
    return out, x[:6]


def band(r, y):
    if not (math.isfinite(y) and y >= 0 and math.isfinite(r) and r > 1):
        raise ValueError("Invalid reference")
    if y == 0:
        return 1.1, 3.0
    return max(1.1, r * (1 - 3 / y)), min(3.0, r * (1 + 3 / y))


def diagnostic(items, k):
    low = high = 0
    start, end = 0.0, math.inf
    inside = True
    for z, x, r, y in items:
        v = z[k]
        e = y * v / r - y
        low += int(e < -3)
        high += int(e > 3)
        left, right = band(r, y)
        start = max(start, left / v)
        end = min(end, right / v)
        inside &= max(min(x), left) <= min(max(x), right)
    miss = low + high
    if not items or (miss == 0 and (not inside or start > end)):
        raise ValueError("Inconsistent diagnostic")
    return {
        "n": 1,
        "requests": len(items),
        "inside": int(inside),
        "complete": int(miss == 0),
        "one_miss": int(miss == 1),
        "many_misses": int(miss >= 2),
        "low": low,
        "high": high,
        "mixed": int(low > 0 and high > 0),
        "one_factor": int(start <= end),
        "increase": int(1 < start <= end),
        "decrease": int(start <= end < 1),
    }


def tables(rows):
    directed = [z for z in rows if z["stats"]]
    out = []
    for group, n, members in (
        ("directed", 70, directed),
        ("inside", 33, [v for v in directed if v["inside"]]),
        ("outside", 37, [v for v in directed if not v["inside"]]),
        ("gain", 13, [v for v in directed if v["gain"]]),
    ):
        if len(members) != n:
            raise ValueError("Changed reachability")
        for k in pred.ARMS:
            s = [z["stats"][k] for z in members]
            sums = {f: sum(v[f] for v in s) for f in s[0]}
            out.append({"group": group, "arm": k, **sums})
    if out[0]["requests"] != 374 or sum(r["count"] for r in rows) != 2477:
        raise ValueError("Changed requests")
    return {"amount_interval_diagnostic.csv": out}


def run(root, paired, refs, archive, published):
    old.private(root)
    folder = root / grade.STUDY
    idx = old.bind(folder, archive)
    tag = old.read(folder / "protocol.json")
    inputs = old.read(root / pred.STUDY / "protocol.json")
    if (
        tag["paired"] != old.digest(paired / "paired.json")
        or tag["refs"] != old.digest(refs)
        or inputs["fit"] != old.digest(root / pred.fit.STUDY / "full/done.json")
        or inputs["archive"]["draw"] != tag["archives"]["draw"]
    ):
        raise ValueError("Wrong source")
    arc = {
        k: old.bind(root / k, v)
        for k, v in {**inputs["archive"], **tag["archives"]}.items()
    }
    db = old.cohort(paired, refs)
    params = {
        k: {f: w.numpy() for f, w in net.state_dict().items()}
        for k, net in pred.fit.load(root).items()
    }
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "archive": archive,
        "fit": inputs["fit"],
        "prediction": old.digest(root / pred.STUDY / "protocol.json"),
        "helpers": [
            old.digest(Path(m.__file__)) for m in (old, pred.fit, model, grade.src.base)
        ],
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            key = f"case_{i:03d}.json"
            score = old.checked(folder, idx, i)
            raw, pr, cr, got = [
                old.checked(root / k, arc[k], i) for k in (*pred.ARCHIVES, pred.STUDY)
            ]
            if (
                got["input"] != [arc[k][key] for k in pred.ARCHIVES]
                or score["input"][-1] != arc[pred.STUDY][key]
            ):
                raise ValueError("Request provenance")
            free = raw["drawings"][raw["owners"]["joint"]]["free"]
            row = {"rank": i, "input": idx[key], "stats": {}, "count": len(got["pred"])}
            check = score["separated"] and score["directed"]
            if check:
                loc = old.checked(
                    root / "closure_localization", arc["closure_localization"], i
                )
                bound = old.checked(
                    root / "conditional_amount_coverage",
                    arc["conditional_amount_coverage"],
                    i,
                )
                mapping = {tuple(a): tuple(b) for a, b in loc["addresses"]}
                gt, decl = grade.src.base.reference(db[i - 1])
                row.update(inside=bound["full"]["interval"], gain=bound["gain"])
            items = []
            for p, c, t in zip(pr["pred"], cr["pred"], got["pred"], strict=True):
                z, x = reconstruct(params, free, p, c, t)
                if check:
                    ends = free["drawing"]["geometry"]["stitches"][t["stitch"]]
                    u, v = [mapping[tuple(ends[a])] for a in (t["side"], 1 - t["side"])]
                    rel = decl.seam_relation_for_stitch(u, v)
                    if (
                        rel.type != "gather"
                        or tuple(rel.args["a"]) != u
                        or tuple(rel.args["b"]) != v
                    ):
                        raise ValueError("Incorrect donor")
                    items.append((z, x, rel.args["r"], gt.edge(v).length()))
            if check:
                for k, s in score["scores"].items():
                    d = diagnostic(items, k)
                    err = math.fsum(
                        abs(y * z[k] / r - y) for z, _, r, y in items
                    ) / len(items)
                    if (
                        d["complete"] != s["complete"]
                        or d["inside"] != row["inside"]
                        or len(items) - d["low"] - d["high"] != s["hits"]
                        or abs(err - s["mean"]) > 1e-9
                    ):
                        raise ValueError("Score drift")
                    row["stats"][k] = d
            rows.append(row)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("archive")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
