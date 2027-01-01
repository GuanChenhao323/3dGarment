"""Check reflected seams and score their independently sealed plan variants."""

import argparse
import json
from collections import Counter
from pathlib import Path

import audit_ordered_instructions as ordered
import networkx as nx
from predict_stitch_program import digest, read

from experiments.structure import reflected_stitches as draw
from experiments.structure import screen_panel_swap as base
from sewable.gen.stitch_program import compact

STUDY = "reflected_stitch_grade"
DRAW = "dcc9c0f5eff53af575b7a1fa0e774d59d6fc451d334c1e0db10d121ff88b372e"
LEVELS = ("structure", "kind", "side", "full")
STATS = ["links", "stitches", "eligible", "fixed", "distinct", "missing", "vacant", "conflict", "partner", "flip", "kind", "side", "amount"]


def library(sizes, links, annot):
    r = draw.reflection(sizes, links)
    _, table = annot
    z = Counter(links=len(links), stitches=len(table) // 2)
    for a, (b, f, p) in table.items():
        if a > b or a not in r or b not in r:
            continue
        z["eligible"] += 1
        u, v = r[a], r[b]
        if {u, v} == {a, b}:
            z["fixed"] += 1
            continue
        z["distinct"] += 1
        if u not in table or table[u][0] != v:
            z["missing"] += 1
            z["vacant" if u not in table and v not in table else "conflict"] += 1
            continue
        z["partner"] += 1
        _, g, q = table[u]
        if g != f:
            continue
        z["flip"] += 1
        if p[0] != q[0]:
            continue
        z["kind"] += 1
        if p[0] != "seam_equal" and p[1] != q[1]:
            continue
        z["side"] += 1
        z["amount"] += int(p[0] == "seam_equal" or abs(p[2] - q[2]) < 1e-6)
    return {k: z[k] for k in STATS}


def annotated(sizes, rows):
    return ordered.annotated(
        (sizes, [(a, b, f) for a, b, f, _ in rows]), ops=[p for *_, p in rows]
    )


def graph(x):
    g = nx.MultiGraph()
    g.add_nodes_from(x[0])
    g.add_edges_from((a[0], b[0]) for a, (b, _, _) in x[1].items() if a < b)
    return g


def local(rows, expected):
    z = Counter()
    for a, b, f, op in rows:
        z["n"] += 1
        if a not in expected or expected[a][0] != b:
            continue
        z["pair"] += 1
        _, flag, mark = expected[a]
        if flag != f:
            continue
        z["flip"] += 1
        value = (
            (op[0], op[1] == 0, op[2], None)
            if op
            else ("seam_equal", False, None, None)
        )
        level = ordered.quality(value, mark)
        for j, k in enumerate(LEVELS[1:], 2):
            z[k] += int(level >= j)
    return {k: z[k] for k in ("n", "pair", "flip", "kind", "side", "full")}


def evaluate(items, sig, ref):
    pred, hist, h = items
    if (
        pred["input"][draw.HEIGHT] != sig[draw.HEIGHT]
        or not pred["rank"] == hist["rank"] == h["rank"]
    ):
        raise ValueError("Unpaired designs")
    sizes = pred["sizes"]
    raw = h["plans"]["height"]
    ss, rr = ordered.named(raw)
    rows = draw.normalize(
        ss, [(*s, o) for s, o in zip(rr, raw["operations"], strict=True)]
    )
    if ss != sizes or rows != draw.normalize(sizes, pred["arms"]["original"]):
        raise ValueError("Changed original")
    target = ordered.annotated(
        ordered.structure(json.loads(ref["geometry_text"])),
        truth=ordered.expected(*ordered.reference(ref)),
    )
    truth = graph(target)
    t = {m: ordered.rings(target, m == "sewn") for m in ("sewn", "exact")}
    names = draw.prior.fit.pairs(ref)
    pairs = [(a, b) for a, b in names if target[0][a] == target[0][b]]
    laws = {
        "source": library(target[0], pairs, target),
        "height": library(sizes, pred["links"], annotated(sizes, rows)),
    }
    scores = {}
    changed = {}
    trace = {}
    cache = {}
    for m, v in pred["arms"].items():
        data = draw.normalize(sizes, v)
        changed[m] = int(data != rows)
        token = compact(data)
        if token not in cache:
            x = annotated(sizes, data)
            y = {k: int(ordered.match(ordered.rings(x, k == "sewn"), t[k])) for k in t}
            if y["exact"] > y["sewn"]:
                raise ValueError("Invalid relaxation")
            cache[token] = {**y, "graph": int(nx.is_isomorphic(graph(x), truth))}
        scores[m] = cache[token]
        if m in ("add", "drop"):
            delta = (
                [s for s in data if s not in rows]
                if m == "add"
                else [s for s in rows if s not in data]
            )
            trace[m] = local(delta, target[1])
            if len(delta) != laws["height"]["vacant"]:
                raise ValueError("Different edit counts")
    return {
        **{k: hist[k] for k in ("group", "unseen", "novel")},
        "laws": laws,
        "scores": scores,
        "changed": changed,
        "trace": trace,
        "abstain": pred["abstain"],
        "unequal": len(names) - len(pairs),
    }


def tables(rows):
    results = {}
    support = []
    edits = []
    for group, n in base.SUPPORT.items():
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Different cohort")
        for source in ("source", "height"):
            pop = [r["laws"][source] for r in seq]
            support.append(
                {
                    "group": group,
                    "source": source,
                    "n": n,
                    **{k: sum(q[k] for q in pop) for k in STATS},
                    "unequal": sum(r["unequal"] for r in seq)
                    if source == "source"
                    else 0,
                    "with_links": sum(q["links"] > 0 for q in pop),
                    "with_vacancy": sum(q["vacant"] > 0 for q in pop),
                    "with_conflict": sum(q["conflict"] > 0 for q in pop),
                }
            )
        for arm in ("add", "drop"):
            pop = [r["trace"][arm] for r in seq]
            edits.append(
                {
                    "group": group,
                    "arm": arm,
                    "designs": len(seq),
                    **{k: sum(q[k] for q in pop) for k in pop[0]},
                }
            )
        for m in draw.MODES:
            for k in ("sewn", "exact"):
                z = Counter()
                for r in seq:
                    a, b = r["scores"][m], r["scores"]["original"]
                    z["changed"] += r["changed"][m]
                    z["abstain"] += r["abstain"] if m == "exchange" else 0
                    z["graph"] += a["graph"]
                    for j, t in enumerate(LEVELS, 1):
                        z[t] += int(a[k] >= j)
                        z[t + "_gain"] += int(a[k] >= j > b[k])
                        z[t + "_loss"] += int(b[k] >= j > a[k])
                results[group, m, k] = {
                    "group": group,
                    "arm": m,
                    "resolution": k,
                    "n": n,
                    **dict(z),
                }
    gate = []
    for m in draw.MODES[1:]:

        def net(g, k, field, arm=m):
            return results[g, arm, k][field] - results[g, "original", k][field]

        a, b = net("all", "sewn", "structure"), net("novel", "sewn", "structure")
        c, d, e = (
            net("all", "exact", "structure"),
            net("all", "sewn", "full"),
            net("all", "exact", "full"),
        )
        gate.append(
            {
                "arm": m,
                "sewn": a,
                "novel": b,
                "exact": c,
                "sewn_full": d,
                "exact_full": e,
                "draw": int((a >= 5 or b >= 2) and min(c, d, e) >= 0),
            }
        )
    return {
        f"reflected_stitch_{k}.csv": v
        for k, v in (
            ("scores", list(results.values())),
            ("laws", support),
            ("edits", edits),
            ("gate", gate),
        )
    }


def run(root, paired, refs, full, published):
    cfg = read(root / draw.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(draw.__file__))
        or cfg["spec"] != digest(draw.SPEC)
        or digest(paired / "paired.json") != draw.prior.fit.PAIRED
    ):
        raise ValueError("Source mismatch")
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "paired": digest(paired / "paired.json"),
        "refs": digest(refs),
        "archives": {
            draw.STUDY: DRAW,
            "corner_grade": base.BASE,
            draw.HEIGHT: draw.prior.source.ARCHIVES[draw.HEIGHT],
        },
    }
    if full:
        draw.store.old.base.check(root / STUDY, "first")
    pop = draw.store.old.cohort(paired, refs)
    draw.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
