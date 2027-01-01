"""Check exact directed proposal membership against native edits, clustered by design."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from predict_stitch_program import digest, read

from experiments.structure import edit_address_capacity as cap
from experiments.structure import edit_scope_proposals as pred

prior = cap.prior


def freeze(group):
    return frozenset((tuple(a), tuple(b)) for a, b in group)


def offers(row, eligible, variable):
    candidates = {}
    for k in pred.ARMS:
        items = row["choices"][k]
        if len(items) > 3:
            raise ValueError("Over budget")
        candidates[k] = [freeze(g) for g in items]
    for k in ("dictionary", "hard_dictionary"):
        candidates[k] = [freeze(g) for g in row[k]]
    for k, groups in candidates.items():
        if len(set(groups)) != len(groups):
            raise ValueError("Duplicate proposals")
        for g in groups:
            if not g or any(pred.key(e) not in eligible for e in g):
                raise ValueError("Absent seam")
            if k in ("panel", "hard", "hard_dictionary") and not g <= variable:
                raise ValueError("Unpredicted variable gather")
    bank = set(candidates["dictionary"])
    if {g for g in bank if g <= variable} != set(candidates["hard_dictionary"]):
        raise ValueError("Inconsistent hard filtering")
    for k in ("hard", "pairs", "soft", "prior"):
        pool = set(candidates["hard_dictionary"]) if k == "hard" else bank
        if not set(candidates[k]) <= pool or len(candidates[k]) != min(3, len(pool)):
            raise ValueError("Different menus")
    return candidates


def summarize(mode, scope, sub, pilot):
    rows = []
    pairs = []
    coverage = [(k, b) for k in pred.ARMS for b in (1, 3)] + [
        (k, 0) for k in ("dictionary", "hard_dictionary")
    ]
    edits = [[frozenset(y) for m, y in r[2] if m == mode and y] for r in sub]
    n = sum(map(len, edits))
    eligible = sum(
        sum(all(pred.key(e) in r[3] for e in y) for y in ys)
        for r, ys in zip(sub, edits, strict=True)
    )
    variables = sum(
        sum(y <= r[4] for y in ys) for r, ys in zip(sub, edits, strict=True)
    )
    values = {}
    for k, b in coverage:
        shown = [set(r[1][k][: b or None]) for r in sub]
        v = [[int(y in opt) for y in ys] for ys, opt in zip(edits, shown, strict=True)]
        values[k, b] = v
        count = sum(map(sum, v))
        rows.append(
            {
                "endpoint": mode,
                "group": scope,
                "method": k,
                "budget": b,
                "designs": len(sub),
                "edits": n,
                "eligible": eligible,
                "variables": variables,
                "hit": count,
                "design_hits": sum(map(any, v)),
                "with_offer": sum(map(bool, shown)),
                "shown": sum(map(len, shown)),
                "observed": sum(
                    len(set(ys) & opt) for ys, opt in zip(edits, shown, strict=True)
                ),
            }
        )
    if pilot:
        return rows, pairs
    rng = np.random.default_rng(1212)
    w = rng.multinomial(len(sub), np.full(len(sub), 1 / len(sub)), size=10000)
    denominator = w @ np.array(list(map(len, edits)))
    if min(denominator) < 1:
        raise ValueError("Empty bootstrap sample")
    for a, c in [
        ("soft", "hard"),
        ("soft", "pairs"),
        ("soft", "prior"),
        ("pairs", "hard"),
        ("pairs", "panel"),
    ]:
        for b in (1, 3):
            delta = [
                [x - y for x, y in zip(left, right, strict=True)]
                for left, right in zip(values[a, b], values[c, b], strict=True)
            ]
            diff = np.asarray(list(map(sum, delta)))
            low, hi = np.quantile((w @ diff) / denominator, [0.025, 0.975])
            pairs.append(
                {
                    "endpoint": mode,
                    "group": scope,
                    "method": a,
                    "control": c,
                    "budget": b,
                    "designs": len(sub),
                    "edits": n,
                    "gain": sum(d.count(1) for d in delta),
                    "loss": sum(d.count(-1) for d in delta),
                    "delta_ppm": round(1e6 * diff.sum() / n),
                    "lo_ppm": round(1e6 * low),
                    "hi_ppm": round(1e6 * hi),
                }
            )
    return rows, pairs


def decision(rows, pairs):
    t = {
        (r["method"], r["group"]): r
        for r in rows
        if r["endpoint"] == "physical" and r["budget"] == 3
    }

    def hits(k, g="unseen"):
        return t[k, g]["hit"]

    (comparison,) = [
        r
        for r in pairs
        if (r["group"], r["endpoint"], r["method"], r["control"], r["budget"])
        == ("unseen", "physical", "soft", "pairs", 3)
    ]
    soft = (
        hits("soft") >= hits("hard") + 5
        and hits("soft") > max(hits("pairs"), hits("prior"))
        and comparison["lo_ppm"] > 0
    )
    lookup = 2 * hits("pairs") >= t["pairs", "unseen"]["eligible"]
    k = "soft" if soft else "pairs" if lookup else "none"
    execute = (
        k != "none"
        and 2 * hits(k) >= t[k, "unseen"]["edits"]
        and hits(k, "novel") >= 20
    )
    return {
        "soft": int(soft),
        "lookup": int(lookup),
        "selected": k,
        "execute": int(execute),
    }


def run(root, paired, refs, source, receipt, full, published):
    store = pred.pred.store.old
    path = root / pred.STUDY
    index = store.bind(path, receipt)
    cfg = read(path / "protocol.json")
    if (
        cfg["code"] != digest(Path(pred.__file__))
        or cfg["spec"] != digest(pred.SPEC)
        or cfg["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Different inputs")
    history = []
    capacity = []
    inputs = []
    for i, a, q, p, ref, g in prior.inputs(root, paired, refs, source, full):
        record = store.checked(path, index, i)
        if record["input"] != q["input"]:
            raise ValueError("Different original question")
        case = prior.evaluate(a, q, p, ref, g)
        history.append(case)
        capacity.extend(cap.events(i, case, p, g["novel"]))
        _, seed, peers, events = case
        eligible = {pred.key((u, v)) for u, v, _ in prior.ordered.named(p)[1]}
        variable = peers["all"] | ({seed} if seed else set())
        inputs.append(
            (g["novel"], offers(record, eligible, variable), events, eligible, variable)
        )
    if full and (
        render(prior.tables(history)) != prior.REPORT.read_bytes()
        or render(cap.table(capacity)) != cap.REPORT.read_bytes()
    ):
        raise ValueError("Different edit events")
    scores = []
    pairs = []
    for mode in prior.MODES:
        for group in ("unseen", "novel"):
            sub = [r for r in inputs if group == "unseen" or r[0]]
            summary, paired_rows = summarize(mode, group, sub, not full)
            scores += summary
            pairs += paired_rows
    result = {"edit_scope_scores": scores}
    if full:
        result.update(edit_scope_pairs=pairs, edit_scope_gate=[decision(scores, pairs)])
    payload = {k + ".csv": render(v).decode("ascii") for k, v in result.items()}
    if full and published:
        for name, csv in payload.items():
            if Path("reports", name).read_bytes() != csv.encode("ascii"):
                raise ValueError("Published results differ")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "source"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
