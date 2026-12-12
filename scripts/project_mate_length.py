"""Project a learned length prior onto a single rule or an empirical set of candidate intervals."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from probe_mate_length import estimate, execute, observations, predict, run

from sewable.check.seamline import seam_line_residual


def interval(length, kind, first_long, factor, slack=0.0):
    if kind == "seam_equal":
        lo, hi = length - slack, length + slack
    elif kind == "ease":
        if first_long:
            lo, hi = length / (1 + factor) - slack, length + slack
        else:
            lo, hi = length - slack, (length + slack) * (1 + factor)
    elif kind == "gather":
        if first_long:
            lo, hi = length / factor - slack, length / factor + slack
        else:
            lo, hi = (length - slack) * factor, (length + slack) * factor
    else:
        raise ValueError("Unknown relation")
    return max(0.0, lo), hi


def project(prior, intervals):
    """Closest minimizer of the sum of absolute distances to the closed intervals."""
    ends = sorted(v for ab in intervals for v in ab)
    n = len(ends) // 2
    return min(max(prior, ends[n - 1]), ends[n]) if n else prior


def learned(table, x):
    pred, _, guess, rows = predict(table, x)
    prior = pred["direct"]
    factor = estimate(rows, guess) if rows else 1.0
    pred["clip"] = project(prior, [interval(x.length, *guess, factor)])
    for name, slack in (("vote", 0.0), ("band", 2.99)):
        pred[name] = project(
            prior,
            (interval(x.length, z.kind, z.first_long, z.factor, slack) for z in rows),
        )
    return pred, rows


def diagnostic(table, x, y):
    pred, rows = learned(table, x)
    cat = (y.kind, y.first_long)
    amount = estimate(rows, cat)
    prior = pred["direct"]
    pred["typed"] = execute(x.length, *cat, amount) if amount is not None else prior
    pred["typed_clip"] = (
        project(prior, [interval(x.length, *cat, amount)])
        if amount is not None
        else prior
    )
    pred["declared"] = execute(x.length, *cat, y.factor)
    pred["declared_clip"] = project(prior, [interval(x.length, *cat, y.factor)])
    return pred


def metrics(anchor, value, y):
    error = abs(value - y.length)
    a, b = (anchor, value) if y.first_long else (value, anchor)
    valid = seam_line_residual(y.kind, a, b, y.factor) <= 3
    return {
        "hit": int(error <= 3),
        "large": int(error > 20),
        "mae": error,
        "valid": int(valid),
        "both": int(error <= 3 and valid),
    }


def evaluate(table, obj):
    stats = defaultdict(Counter)
    for x, y in observations(obj):
        pred = diagnostic(table, x, y)
        scores = {m: metrics(x.length, v, y) for m, v in pred.items()}
        result = {"n": 1}
        for m, d in scores.items():
            result.update({m + "_" + k: v for k, v in d.items()})
            delta = d["both"] - scores["direct"]["both"]
            result[m + "_fix"] = int(delta > 0)
            result[m + "_harm"] = int(delta < 0)
        for group in ("all", y.kind):
            stats[group].update(result)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paired", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.paired, a.out, evaluator=evaluate, implementation=__file__)
