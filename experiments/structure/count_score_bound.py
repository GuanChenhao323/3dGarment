"""Audit all shared score interpolations, including isolated exact ties."""

import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from experiments.structure import grade_contact_counts as previous

old = previous.old
model = previous.model
vote = previous.vote
SPEC = Path("docs/count-score-bound.md")
STUDY = "count_score_bound"
ARCHIVES = {
    **previous.ARCHIVES,
    previous.STUDY: "a32d54ca627ba6ad04e05d6a7cc89aec0f812f9f3720cf7c7e5e31e1e0e3541b",
    vote.src.STUDY: vote.SOURCES[vote.src.STUDY],
}
NAMES = ("signed", "program", "unseen", "novel", "unsupported")


def lines(left, right):
    """Exact affine lines in intercept and slope form."""
    if not 1 <= len(left) <= 4:
        raise ValueError("Proposal count")
    return [
        (Fraction(a), Fraction(b) - Fraction(a))
        for a, b in zip(left, right, strict=True)
    ]


def pick(scores, w):
    return max(range(len(scores)), key=lambda i: scores[i][0] + w * scores[i][1])


def events(scores):
    out = set()
    for (a, b), (c, d) in combinations(scores, 2):
        if b != d:
            t = (c - a) / (b - d)
            if 0 <= t <= 1:
                out.add(t)
    return out


def evaluate(items, sig):
    p, g, v, _, checked, fresh = items
    if checked["input"] != sig[:4] or sig[-1] != p["input"][0]:
        raise ValueError("Changed source")
    recomputed = previous.evaluate(items[:4], sig[:4])
    if any(checked[k] != x for k, x in recomputed.items()):
        raise ValueError("Previous score drift")
    bank = "distinct"
    heads = p["outputs"][bank]
    option = g["outputs"][bank]
    costs = [o["candidate"]["fine"] for o in fresh["items"]]
    if min(costs) < costs[0] - 1e-5:
        raise ValueError("Nonoptimal first")
    data = {
        "planner": [-max(c, costs[0]) for c in costs],
        "vote": v["outputs"][bank]["support"],
    }
    for k in ("direct", "parts"):
        data[k] = [a[k] for a in heads["scores"]]
    picks = {"planner": 0, "vote": v["outputs"][bank]["pick"], **heads["pick"]}
    if any(pick(lines(a, a), 0) != picks[k] for k, a in data.items()):
        raise ValueError("Changed endpoint ranking")
    flags = []
    for q in option["items"]:
        s = q["sewn"]
        flags.append(
            [
                s,
                q["program"],
                s * checked["unseen"],
                s * checked["novel"],
                s * checked["unsupported"],
            ]
        )
    if len(flags) != len(set(option["counts"])) or any(
        len(a) != len(flags) for a in data.values()
    ):
        raise ValueError("Distinct list drift")
    return {"data": data, "flags": flags, "clamped": sum(c < costs[0] for c in costs)}


def sweep(all_lines, values):
    n = len(all_lines)
    if not n or n != len(values):
        raise ValueError("No plans")
    marks = defaultdict(set)
    marks[Fraction(0)] = set(range(n))
    marks[Fraction(1)] = set(range(n))
    for i, seq in enumerate(all_lines):
        for w in events(seq):
            marks[w].add(i)
    positions = sorted(marks)
    selected = [None] * n
    visited = [set() for _ in range(n)]
    total = [0] * len(NAMES)
    states = []

    def update(w, indices):
        for i in indices:
            nxt = pick(all_lines[i], w)
            prev = selected[i]
            if nxt == prev:
                continue
            visited[i].add(nxt)
            for j, v in enumerate(values[i][nxt]):
                total[j] += v - (values[i][prev][j] if prev is not None else 0)
            selected[i] = nxt
        if len(states) in (
            0,
            1,
            len(positions) - 1,
            2 * len(positions) - 3,
            2 * len(positions) - 2,
        ):
            check = [values[i][pick(seq, w)] for i, seq in enumerate(all_lines)]
            if [sum(x) for x in zip(*check, strict=True)] != total:
                raise ValueError("Sweep drift")
        states.append(tuple(total))

    for j, w in enumerate(positions):
        update(w, marks[w])
        if j + 1 < len(positions):
            update((w + positions[j + 1]) / 2, marks[w])
    return states, visited


def bounds(rows, a, b):
    seq = [lines(r["data"][a], r["data"][b]) for r in rows]
    values = [r["flags"] for r in rows]
    states, visited = sweep(seq, values)
    independent = sum(
        max(v[j][0] for j in subset) for v, subset in zip(values, visited, strict=True)
    )
    feasible = [
        s for s, p, u, n, z in states if p >= 100 and u >= 29 and n >= 5 and z >= 1
    ]
    no_drop = [z for s, _, _, _, z in states if s >= 311]
    return {
        "base": a,
        "reader": b,
        "n": len(rows),
        "points": (len(states) + 1) // 2,
        "clamped": sum(r["clamped"] for r in rows),
        "start": states[0][0],
        "end": states[-1][0],
        "best": max(r[0] for r in states),
        "independent": independent,
        "safe": max(feasible, default=-1),
        "unsupported": max(no_drop, default=-1),
        "advance": int(max(feasible, default=-1) >= 316),
    }


def tables(rows):
    results = [
        bounds(rows, a, b) for a in ("planner", "vote") for b in ("direct", "parts")
    ]
    for r in results:
        if (
            r["start"] != {"planner": 301, "vote": 311}[r["base"]]
            or r["end"] != {"direct": 289, "parts": 282}[r["reader"]]
        ):
            raise ValueError("Endpoint score mismatch")
    return {"count_score_bound.csv": results}


def run(root, published):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    source = old.read(root / previous.STUDY / "protocol.json")
    if source["code"] != old.digest(Path(previous.__file__)) or source[
        "spec"
    ] != old.digest(previous.pred.fit.SPEC):
        raise ValueError("Stale predictions")
    stamp = {
        "code": old.digest(Path(__file__)),
        "archives": ARCHIVES,
        "spec": old.digest(SPEC),
        "modules": [
            old.digest(Path(m.__file__))
            for m in (previous, previous.pred, previous.prior, old, model, vote)
        ],
        "helpers": model.signature(("summarize_visual_mates",)),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Updated protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            rows.append({"rank": i, "input": sig, **evaluate(items, sig)})
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
