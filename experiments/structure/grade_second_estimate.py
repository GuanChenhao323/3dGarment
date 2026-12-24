"""Pair risk decisions with checker, shape and directed excess records."""

import argparse
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import interval

from experiments.structure import partial_residuals as residual
from experiments.structure import second_estimate as src

STUDY = "grade_second_estimate"
SPEC = src.SPEC
CHECK = "b7003906fd1312d705203339de5b8824b8dd8c25fad5571f1ab7bdb8415162fe"
EXCESS = "4bbf3e722ea7db426e58165692d0c4d734f8e1710c70134a842c74bbeba12881"
METHODS = ("projected", "minimum", "cut", "advice")
FIELDS = (
    "t2",
    "verified",
    "joint",
    "own",
    "cut",
    "repair",
    "harm",
    "net",
    "iou",
    "f1",
    "fixed",
    "broken",
    "directed",
    "saved",
)
PAIRS = (
    ("minimum", "projected"),
    ("cut", "projected"),
    ("advice", "projected"),
    ("advice", "cut"),
    ("advice", "minimum"),
)


def merge(d, x, y):
    if d is None:
        if x or y:
            raise ValueError("Rejection changed")
        return None
    if (
        not x
        or not y
        or x["scores"]["projected"]["own"] != d["own"]
        or d["cut"] > d["advice"]
    ):
        raise ValueError("Changed outcome")
    values = {}
    for m in METHODS[:2]:
        s = x["scores"][m]
        z = residual.totals(list(y["scores"][m].values()))
        if (
            s["repair"] != z["repair"]
            or s["harm"] != z["harm"]
            or z["matched"] != x["matched"]
        ):
            raise ValueError("Inconsistent grades")
        values[m] = [s[k] for k in FIELDS[:8]] + [
            s["iou_ppm"] / 1e6,
            s["f1_ppm"] / 1e6,
            z["fixed"],
            z["broken"],
            z["net"],
            z["saved"],
        ]
    return {"choice": d, "values": values}


def vector(row, m):
    if not row:
        return np.zeros(len(FIELDS))
    mode = m if m in METHODS[:2] else "minimum" if row["choice"][m] else "projected"
    return np.array(row["values"][mode])


def decide(index, m):
    ok = True
    for arm in src.ARMS:
        a = index[arm, m]
        b = index[arm, "projected"]
        ok &= (
            b["saved"] > 0
            and a["saved"] >= 0.75 * b["saved"]
            and a["cut"] < b["cut"]
            and all(a[k] >= b[k] for k in ("t2", "verified", "joint", "own", "f1"))
        )
    a, b, c = [index["program", k] for k in (m, "projected", "cut")]
    return int(
        ok
        and a["broken"] <= 0.75 * b["broken"]
        and a["directed"] >= b["directed"]
        and (
            m != "advice"
            or (a["broken"] < c["broken"] and a["directed"] >= c["directed"])
        )
    )


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Missing population")
    out = []
    pairs = []
    index = {}
    for arm in src.ARMS:
        sub = [r[arm] for r in rows]
        choices = [x["choice"] for x in sub if x]
        data = {}
        for m in METHODS:
            z = np.stack([vector(x, m) for x in sub])
            data[m] = z
            r = dict(zip(FIELDS, z.sum(0), strict=True))
            index[arm, m] = r
            switched = (
                sum(x[m] for x in choices)
                if m in METHODS[2:]
                else len(choices) * int(m == "minimum")
            )
            out.append(
                {
                    "arm": arm,
                    "policy": m,
                    "n": 500,
                    "rejected": 500 - len(choices),
                    "screen": sum(x["cut"] for x in choices),
                    "switched": switched,
                    **{k: int(r[k]) for k in FIELDS[:-1] if k not in ("iou", "f1")},
                    "iou_ppm": round(r["iou"] * 2000),
                    "f1_ppm": round(r["f1"] * 2000),
                    "saved_um": round(r["saved"] * 1000),
                }
            )
        for left, right in PAIRS:
            diff = data[left] - data[right]
            for k, d, (mid, lo, hi) in zip(FIELDS, diff.T, interval(diff), strict=True):
                pairs.append(
                    {
                        "arm": arm,
                        "policy": left,
                        "base": right,
                        "metric": k,
                        "n": 500,
                        "up": int((d > 1e-9).sum()),
                        "down": int((d < -1e-9).sum()),
                        "diff_millionths": int(mid),
                        "lo": int(lo),
                        "hi": int(hi),
                    }
                )
    return {
        "advice_scores.csv": out,
        "advice_pairs.csv": pairs,
        "advice_gate.csv": [
            {"policy": m, "pass": decide(index, m)} for m in METHODS[2:]
        ],
    }


def run(root, published):
    src.base.private(root)
    studies = {
        src.STUDY: digest(root / src.STUDY / "all/done.json"),
        residual.prev.STUDY: CHECK,
        residual.STUDY: EXCESS,
    }
    arc = [(root / k, src.bind(root / k, h)) for k, h in studies.items()]
    d = read(root / src.STUDY / "protocol.json")
    if (
        d["parent"] != residual.BLIND
        or d["code"] != digest(Path(src.__file__))
        or d["spec"] != digest(SPEC)
    ):
        raise ValueError("Different selector")
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": studies,
        "helpers": src.base.signature(("summarize_visual_mates",)),
        "measure": digest(Path(residual.__file__)),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Different protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            key = f"case_{i:03d}.json"
            sig = [idx[key] for _, idx in arc]
            d, x, y = [src.base.archive(p, idx, i) for p, idx in arc]
            if d["input"] != x["input"][0] or y["input"] != [d["input"], sig[1]]:
                raise ValueError("Unpaired decisions")
            rows.append(
                {
                    "rank": i,
                    "input": sig,
                    **{k: merge(d["arms"][k], x[k], y[k]) for k in src.ARMS},
                }
            )
        src.writer.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
