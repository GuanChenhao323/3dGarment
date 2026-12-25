"""Bound any layout-only directed mask using counts before assigning individual seams."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.structure import grade_paired_roles as grade
from experiments.structure import plan_matched_exchange as exchange
from sewable.gen.stitch_program import compact

old = grade.old
model = grade.model
STUDY = "layout_count_bound"
SPEC = Path("docs/layout-count-bound.md")
ARCHIVES = {
    "plans": exchange.ARCHIVES["plans"],
    "audit_vector_correspondence": old.ARCHIVES["audit_vector_correspondence"],
    exchange.STUDY: "0fbb8bb76dcd8ff0dbaa7d21a038b1bb469cb32b739b7d304ac53a2d093ee927",
    grade.STUDY: "1186a566fc60be9034cbd98f3ca4fb9f667c6efac9481b69a3b8e62d311013f1",
}


def evaluate(items, sig, ref, index, i):
    plan, v, prev, z = items
    if prev["input"][0] != sig[0] or z["input"][-1] != sig[2]:
        raise ValueError("Changed sources")
    key = compact(plan["plans"]["joint"]["actions"])
    owner = index.setdefault(key, i)
    flag = v["levels"]["oriented"]
    if owner != z["key"] or flag != z["order"]:
        raise ValueError("Changed grouping")
    gt, relations = grade.sep.base.reference(ref)
    count = sum(
        relations.seam_relation_for_stitch(t.a, t.b).type == "gather"
        for t in gt.stitches
    )
    if flag and count != len(prev["target"]):
        raise ValueError("Count changed by transfer")
    hits = {k: z["scores"][k]["sides"] for k in grade.ARMS}
    if max(hits.values()) > flag:
        raise ValueError("Incompatible success")
    return {
        "rank": i,
        "input": sig,
        "key": owner,
        "order": flag,
        "count": count,
        "hits": hits,
    }


def bound(rows):
    counts = Counter(r["count"] for r in rows if r["order"])
    return max(counts.values(), default=0)


def summary(groups, group, arm):
    n = np.array([len(g) for g in groups])
    cap = np.array([bound(g) for g in groups])
    hits = np.array([sum(r["hits"][arm] for r in g) for g in groups])
    d = hits - cap
    m = len(n)
    if m < 2:
        raise ValueError("Need multiple streams")
    weights = np.random.default_rng(1212).multinomial(m, np.full(m, 1 / m), size=10000)
    lo, hi = np.quantile((weights @ d) / (weights @ n), [0.025, 0.975])
    hist = Counter(map(int, d))
    row = {
        "group": group,
        "arm": arm,
        "n": int(n.sum()),
        "streams": m,
        "bound": int(cap.sum()),
        "hits": int(hits.sum()),
        "net": int(d.sum()),
        "positive": int(sum(d > 0)),
        "negative": int(sum(d < 0)),
        "tie": hist[0],
        "gain": int(d[d > 0].sum()),
        "loss": int(-d[d < 0].sum()),
        "max": int(d.max()),
        "min_without_one": int(d.sum() - d.max()),
        "delta_ppm": round(1e6 * float(d.sum() / n.sum())),
        "lo": round(1e6 * float(lo)),
        "hi": round(1e6 * float(hi)),
    }
    return row, [
        {"group": group, "arm": arm, "net": k, "streams": hist[k]} for k in sorted(hist)
    ]


def tables(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["key"]].append(r)
    totals = []
    bins = []
    for group, n, m, limit in (
        ("repeat", 259, 67, 163),
        ("singleton", 241, 241, 104),
        ("all", 500, 308, 267),
    ):
        subset = [
            g
            for g in groups.values()
            if group == "all" or (len(g) > 1) == (group == "repeat")
        ]
        for arm in grade.ARMS:
            row, hist = summary(subset, group, arm)
            if (row["n"], row["streams"], row["bound"]) != (n, m, limit):
                raise ValueError("Earlier bound did not reproduce")
            totals.append(row)
            bins.extend(hist)
    return {"layout_bound_bins.csv": bins, "layout_bound_counts.csv": totals}


def run(root, paired, refs, published):
    old.private(root)
    tag = old.read(root / grade.STUDY / "protocol.json")
    if tag["paired"] != old.digest(paired / "paired.json") or tag["refs"] != old.digest(
        refs
    ):
        raise ValueError("Target drift")
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "paired": tag["paired"],
        "refs": tag["refs"],
        "modules": [
            old.digest(Path(m.__file__))
            for m in (grade, model, old, exchange, grade.sep.base)
        ],
        "helpers": model.signature(("score_stitch_program",)),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    cohort = old.cohort(paired, refs)
    index = {}
    rows = []
    for i in range(1, 501):
        sig = [f[f"case_{i:03d}.json"] for _, f in arc]
        rows.append(
            evaluate(
                [old.checked(p, f, i) for p, f in arc], sig, cohort[i - 1], index, i
            )
        )
        if i == 8:
            model.save(out, "first", rows, published)
    model.save(out, "all", rows, published, tables(rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
