"""Measure request residuals through allocation, closure, serialization and solving."""

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from free_boundary_lengths import restore
from predict_stitch_program import digest, read
from score_stitch_program import parse_output

from experiments.structure import draw_corner_requests as draw
from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import compact, expand

STAGES = ("before", "goals", "after", "raw", "final")
KINDS = ("all", "seam_equal", "ease", "gather")


def error(x, code):
    a, b = x
    if not all(math.isfinite(v) and v >= 0 for v in x):
        raise ValueError("Bad lengths")
    if code == 0:
        return abs(a - b)
    kind, side, value = code
    return seam_line_residual(kind, *((b, a) if side else (a, b)), value)


def oracle_goal(x, code):
    # Compare Euclidean distances to both boundary rays and the input if feasible.
    if code == 0:
        return [sum(x) / 2] * 2
    kind, side, value = code
    a, b = x[::-1] if side else x
    if kind == "ease" and b <= a <= (1 + value) * b:
        return list(x)
    options = []
    for r in [1.0, 1 + value] if kind == "ease" else [value]:
        z = (a * r + b) / (r * r + 1)
        options.append([r * z, z])
    out = min(options, key=lambda w: math.hypot(w[0] - a, w[1] - b))
    return out[::-1] if side else out


def pairs(q, obj):
    return [[q.edge(tuple(k)).length() for k in st[:2]] for st in obj["stitches"]]


def measure(arm, row, rules):
    m, c, p = draw.ARMS[arm]
    codes = rules[p]
    d = row["drawing"]
    obj = d["geometry"]
    expand(obj, codes)
    goals = row["goals"]
    if m in ("coupled", "late"):
        for x, t, y in zip(row["before"], rules[c], goals, strict=True):
            if any(
                abs(a - b) > 0.001 + 1e-6 * abs(a)
                for a, b in zip(oracle_goal(x, t), y, strict=True)
            ):
                raise ValueError("Unexpected goal")
    elif goals != row["before"]:
        raise ValueError("Independent targets changed")
    values = {k: row[k] for k in STAGES[:3]}
    if d["status"] == "ok":
        q = parse_output(compact(obj), "geometry")[0]
        values["raw"] = pairs(q, obj)
        if row["rules"][p] != codes:
            raise ValueError("Changed rule")
        sol = row["solutions"][p]
        if sol["status"] == "ok":
            values["final"] = pairs(restore(q, **sol["step"]), obj)
    return {
        k: [error(pair, t) for pair, t in zip(x, codes, strict=True)]
        for k, x in values.items()
    }


def collect(counts, arm, codes, errors):
    for kind in KINDS:
        ids = [
            i
            for i, r in enumerate(codes)
            if kind == "all" or ("seam_equal" if not r else r[0]) == kind
        ]
        if not ids:
            continue
        last = None
        for stage in STAGES:
            t = counts[arm, kind, stage]
            t["designs"] += 1
            t["seams"] += len(ids)
            if stage not in errors:
                t["unavailable"] += 1
                continue
            bad = {i for i in ids if errors[stage][i] > 3}
            t["bad"] += len(bad)
            t["satisfied"] += int(not bad)
            if last is not None:
                t["repaired"] += len(last - bad)
                t["introduced"] += len(bad - last)
            last = bad


def run(root, receipt, grade=None, first=False):
    folder = root / draw.STUDY
    cfg = read(folder / "protocol.json")
    if cfg["code"] != digest(Path(draw.__file__)) or cfg["spec"] != digest(
        draw.train.SPEC
    ):
        raise ValueError("Drift")
    src = draw.store.old.bind(folder, receipt)
    plan = draw.source.blind.spatial.STUDY
    plans = draw.store.old.bind(root / plan, draw.ARCHIVES[plan])
    if grade:
        from experiments.structure.grade_corner_requests import STUDY

        history = draw.store.old.bind(root / STUDY, grade)
    counts = defaultdict(Counter)
    for i in range(1, 9 if first else 501):
        r = draw.store.old.checked(folder, src, i)
        name = f"case_{i:03d}.json"
        if r["input"][plan] != plans[name]:
            raise ValueError("Wrong plan")
        rules = draw.requests(
            draw.store.old.checked(root / plan, plans, i)["plans"]["height"]
        )
        if grade:
            g = draw.store.old.checked(root / STUDY, history, i)
            if g["input"][draw.STUDY] != src[name]:
                raise ValueError("Wrong grade")
        for arm, (_, _, policy) in draw.ARMS.items():
            row = r["drawings"][r["owners"][arm]]
            errors = measure(arm, row, rules)
            collect(counts, arm, rules[policy], errors)
            if grade:
                for stage in ("raw", "final"):
                    z = g["scores"][arm][stage]
                    if z["valid"] != int(stage in errors) or (
                        stage in errors
                        and sum(v > 3 for v in errors[stage]) != z["self_bad"]
                    ):
                        raise ValueError("Restored residuals disagree")
    out = csv.writer(sys.stdout, lineterminator="\n")
    fields = (
        "designs",
        "seams",
        "unavailable",
        "satisfied",
        "bad",
        "repaired",
        "introduced",
    )
    out.writerow(("arm", "kind", "stage", *fields))
    for k, t in counts.items():
        out.writerow((*k, *(t[v] for v in fields)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("receipt")
    p.add_argument("--grade")
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
