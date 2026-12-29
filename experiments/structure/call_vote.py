"""Measure type errors and plurality changes for a partition of seams."""

from collections import Counter
from random import Random


def vote(rows):
    counts = Counter(r["pred"] for r in rows)
    winner, top = counts.most_common(1)[0]
    return winner if list(counts.values()).count(top) == 1 else None


def changes(groups):
    gain = loss = 0
    for group in groups:
        win = vote(group)
        if win is None:
            continue
        for r in group:
            a = r["pred"] == r["truth"]
            b = win == r["truth"]
            gain += int(b and not a)
            loss += int(a and not b)
    return gain, loss


def analyze(rows):
    homogeneous = len({r["truth"] for r in rows}) == 1
    same = len({r["pred"] for r in rows}) == 1
    good = [r for r in rows if r["truth"] == r["pred"]]
    bad = [r for r in rows if r["truth"] != r["pred"]]
    other = sum(any(r["pair"] != v["pair"] for v in good) for r in bad)
    n = len(bad)
    gain, loss = changes([rows])
    return {
        "calls": 1,
        "segments": len(rows),
        "mixed": int(not homogeneous),
        "wrong_calls": int(n > 0),
        "errors": n,
        "missing": int(rows[0]["missing"]),
        "mixed_errors": n * int(not homogeneous),
        "single": n * int(len(rows) == 1),
        "unanimous": n * int(homogeneous and same and len(rows) > 1),
        "split_wrong": n * int(homogeneous and not same and not good),
        "sibling": n * int(homogeneous and bool(good)),
        "other_pair": other * int(homogeneous),
        "gain": gain,
        "loss": loss,
    }


def simulate(groups, rank):
    rng = Random(258 * 1000 + rank)
    flat = [r for group in groups for r in group]
    out = []
    for _ in range(200):
        rng.shuffle(flat)
        shuffled = []
        start = 0
        for g in groups:
            shuffled.append(flat[start : start + len(g)])
            start += len(g)
        out.append(list(changes(shuffled)))
    return out
