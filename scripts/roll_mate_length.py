"""Stress-test learned parameter reuse under self-fed earlier partner predictions."""

import argparse
import csv
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median

from learn_shared_mates import METHODS, train
from predict_stitch_program import digest, read, record_json
from probe_mate_length import observations, predict, run
from project_mate_length import metrics
from summarize_mate_length import KINDS, describe, table

ARMS = ("direct", "geometric", "shared", "geo_roll", "rule_roll")


def rollout(model, panels):
    """Only this function sees the rolling input stream. One block of anchors at a time."""
    base, links = model
    past = {m: [] for m in METHODS[1:]}
    for batch in panels:
        pending = []
        for x in batch:
            direct = predict(base, x)[0]["direct"]
            d = {"direct": (direct, 0)}
            for m in METHODS[1:]:
                votes = [
                    factor ** links[m, (x[:4], r)]
                    for r, factor in past[m]
                    if (m, (x[:4], r)) in links
                ]
                val = x.length * median(votes) if votes else direct
                d[m] = (val, int(bool(votes)))
                if min(x.length, val) > 0:
                    ratio = max(x.length, val) / min(x.length, val)
                    if ratio >= 1.1:
                        pending.append((m, x[:4], ratio))
            yield d
        for m, key, factor in pending:
            past[m].append((key, factor))


def evaluate(model, obj):
    rank = {p["name"]: i for i, p in enumerate(obj["panels"])}
    ordered = sorted(observations(obj), key=lambda t: rank[t[0].second])
    blocks = [[x for x, _ in g] for _, g in groupby(ordered, key=lambda t: t[0].second)]
    result = defaultdict(Counter)
    for (x, y), d in zip(ordered, rollout(model, blocks), strict=True):
        direct = metrics(x.length, d["direct"][0], y)
        row = {"n": 1}
        for m, new in zip(METHODS, ("direct", "geo_roll", "rule_roll"), strict=True):
            v, used = d[m]
            scores = metrics(x.length, v, y)
            row[new + "_used"] = used
            row.update({new + "_" + k: v for k, v in scores.items()})
            diff = scores["both"] - direct["both"]
            row[new + "_fix"] = int(diff > 0)
            row[new + "_harm"] = int(diff < 0)
        for group in ("all", y.kind):
            result[group].update(row)
    return result


def summarize(a, b, control):
    paths = [x / "results.csv" for x in (a, b, control)]
    if len({read(x / "protocol.json")["inputs"] for x in (a, b, control)}) != 1 or read(
        a / "training.json"
    ) != read(b / "training.json"):
        raise ValueError("Inputs changed")
    merged = []
    for x, y, z in zip(*map(table, paths), strict=True):
        # Controls are summed in panel completion order vs original stitch order.
        if any(
            (not abs(x[k] - r[k]) <= 1e-8) if k.endswith("_mae") else x[k] != r[k]
            for r in (y, z)
            for k in x.keys() & r.keys()
        ):
            raise ValueError("Unpaired controls")
        for r in (x, y):
            for m in ARMS:
                if (
                    m + "_both" in r
                    and r[m + "_both"]
                    != r["direct_both"] + r[m + "_fix"] - r[m + "_harm"]
                ):
                    raise ValueError("Unreconciled counts")
        merged.append({**x, **y})
    if len(merged) not in (128, 2000):
        raise ValueError("Missing designs")
    rows = []
    for name, code in (("total", None), ("seen", 1), ("unseen", 0)):
        for kind in KINDS:
            group = [
                r
                for r in merged
                if r["kind"] == kind and (code is None or code == r["seen"])
            ]
            for baseline, methods in (
                ("direct", ARMS),
                ("geometric", ("shared",)),
                ("geo_roll", ("rule_roll",)),
            ):
                for row in describe(group, methods, baseline):
                    used = sum(r[row["method"] + "_used"] for r in group)
                    # Repair and harm counts always use the original direct baseline.
                    rows.append(
                        {
                            "support": name,
                            "kind": kind,
                            "contrast": baseline,
                            "used": used,
                            **row,
                        }
                    )
    record_json(
        b / "summary_inputs.json",
        {
            "inputs": [digest(p) for p in paths],
            "code": {
                p: digest(Path(__file__).with_name(p + ".py"))
                for p in (
                    "roll_mate_length",
                    "learn_shared_mates",
                    "summarize_mate_length",
                    "project_mate_length",
                    "probe_mate_length",
                )
            },
        },
    )
    with (b / "summary.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "teacher", "control", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.paired, a.out, evaluator=evaluate, implementation=__file__, trainer=train)
    summarize(a.teacher, a.out, a.control)
