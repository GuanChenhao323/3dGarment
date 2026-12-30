"""Cross-check edit budgets directly on serialized panel openings and closures."""

import argparse
from collections import Counter
from pathlib import Path

from anonymous_pattern import CLOSE, END, FREE, LIMIT, MAX_LIVE, NEXT, OPEN
from predict_stitch_program import digest, read

from experiments.structure import grade_edit_margin as grade

gen = grade.gen
STUDY = "edit_margin_audit"
SPEC = Path("docs/edit-margin-audit.md")
KINDS = ("presence", "fixed", "changed")
LEVELS = ("incidence", "oriented")


def graph(p):
    slots = p["slots"]
    if slots != sorted(set(slots)) or not slots or len(p["actions"]) > LIMIT:
        raise ValueError("Invalid panel roster")
    stack = []
    uses = set()
    stitches = []
    links = Counter()
    panel = edge = 0
    for j, t in enumerate(p["actions"]):
        if t in (NEXT, END):
            if edge < 3 or (t == END) != (j + 1 == len(p["actions"])):
                raise ValueError("Termination")
            panel += 1
            edge = 0
            continue
        here = [f"p{panel:03d}", edge]
        edge += 1
        if t == FREE:
            continue
        if OPEN <= t < CLOSE:
            if len(stack) >= MAX_LIVE:
                raise ValueError("Too many pending stitches")
            stack.append((here, *divmod(t - OPEN, 2)))
        elif CLOSE <= t < CLOSE + len(stack):
            other, reverse, flip = stack.pop(CLOSE - t - 1)
            a, b = (here, other) if reverse else (other, here)
            stitches.append([a, b, flip])
            uses.update((tuple(a), tuple(b)))
            links[slots[int(other[0][1:])], slots[panel]] += 1
        else:
            raise ValueError("Invalid pointer")
    # Commands follow lexicographic endpoint order, independent of closure order.
    stitches.sort()
    if (
        panel != len(slots)
        or edge
        or not stitches
        or stack
        or stitches != p["stitches"]
        or len(uses) != 2 * len(stitches)
    ):
        raise ValueError("Actions and addresses disagree")
    for field in ("mode", "operations"):
        for op, (a, b, _) in zip(p[field], stitches, strict=True):
            if op == 0:
                continue
            kind, side, x = op
            if (
                side not in (0, 1)
                or tuple((a, b)[side]) not in uses
                or not (
                    (kind == "ease" and 0 <= x <= 0.5)
                    or (kind == "gather" and 1.1 <= x <= 3)
                )
            ):
                raise ValueError("Invalid instruction")
    return {**{(s,): 1 for s in slots}, **links}


def deltas(g, h):
    diff = {k for k in g.keys() | h.keys() if g.get(k) != h.get(k)}
    n = sum(y for key, y in h.items() if len(key) == 2)
    base = sum(y for key, y in g.items() if len(key) == 2)
    return len(diff), "changed" if n != base else "fixed" if any(
        len(k) == 2 for k in diff
    ) else "presence"


def validate(plans):
    pool = {}
    lists = {}
    kinds = {}
    base = plans["sum"]["entries"][0]
    if base != plans["margin"]["entries"][0]:
        raise ValueError("Mismatched first drawing")
    g = graph(base)
    for k in gen.ARMS:
        lists[k] = []
        for j, p in enumerate(plans[k]["entries"]):
            h = graph(p)
            key = tuple(sorted(h.items()))
            d, kind = deltas(g, h)
            if key in lists[k] or d != p["changes"] or bool(d) != bool(j):
                raise ValueError("Graph identity or distance drift")
            lists[k].append(key)
            kinds[key] = kind
            gap = p["fine"] - base["fine"]
            if gap < -gen.EPS or (
                key in pool and abs(pool[key]["sum"] - gap) > 2 * gen.EPS * max(1, d)
            ):
                raise ValueError("Inconsistent objective for graph")
            pool[key] = {"sum": gap, "margin": gap / max(d, 1)}
    for k, seq in lists.items():
        allowed = set(pool) - {seq[0]}
        for x in seq[1:]:
            if pool[x][k] > min(pool[y][k] for y in allowed) + 3 * gen.EPS:
                raise ValueError("Cheaper eligible graph")
            allowed.remove(x)
    return {k: ["anchor"] + [kinds[x] for x in seq[1:]] for k, seq in lists.items()}


def examine(items, sig):
    row, checks = items
    if checks["input"][gen.STUDY] != sig[gen.STUDY]:
        raise ValueError("Different plans")
    types = validate(row["plans"])
    answer = {}
    for k, other in (("margin", "sum"), ("sum", "margin")):
        seq = checks["scores"][k]
        if len(seq) != len(types[k]):
            raise ValueError("Unmatched list")
        data = dict(Counter(types[k][1:]))
        for m in LEVELS:
            p = m + "_"
            ix = next((j for j, x in enumerate(seq) if x[m]), None)
            if ix is not None and not checks["outputs"][other + "_list"][m]:
                if not ix:
                    raise ValueError("Missed shared anchor")
                data[p + types[k][ix]] = 1
                data[p + "total_available"] = int(
                    checks["outputs"][other + "_list"]["stitches"]
                )
        answer[k] = data
    return {**{k: checks[k] for k in ("novel", "unseen", "missing")}, "result": answer}


def tables(rows):
    report = []
    fields = (
        *KINDS,
        *(m + "_" + x for m in LEVELS for x in (*KINDS, "total_available")),
    )
    for g, n in {**grade.old.SUPPORT, "missing": 26}.items():
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Wrong count")
        for k in gen.ARMS:
            report.append(
                {
                    "group": g,
                    "arm": k,
                    "n": n,
                    **{f: sum(r["result"][k].get(f, 0) for r in sub) for f in fields},
                }
            )
    return {"edit_margin_audit.csv": report}


def run(root, study, archive, full, published):
    cfg = read(root / grade.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(grade.__file__))
        or cfg["archives"][gen.STUDY] != study
        or cfg["spec"] != digest(gen.SPEC)
    ):
        raise ValueError("Grade mismatch")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": {gen.STUDY: study, grade.STUDY: archive},
        "modules": [digest(Path(x.__file__)) for x in (grade, gen, gen.store)],
    }
    if full:
        gen.store.old.base.check(root / STUDY, "first")
    gen.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: examine(items, sig),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("study")
    p.add_argument("archive")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
