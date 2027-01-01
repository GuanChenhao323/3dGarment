"""Evaluate simultaneous mirror decisions against independent reference programs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import networkx as nx
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read

from experiments.structure import grade_reflected_stitches as base
from experiments.structure import reflection_decoder as draw

STUDY = "reflection_decoder_grade"
HISTORY = "b3a792738335c3d2ec5e64ce829ced687e5d493a52fbddff5238c84b11f75856"
src = draw.src
ordered = base.ordered
ARMS = ("height", *draw.ARMS)
COMPARE = [(x, "height") for x in draw.ARMS] + [("mask", "size"), ("joint", "mask")]
METRICS = (
    "graph",
    "order",
    "exact",
    "full",
    "exact_full",
    "missing",
    "extras",
    "correct",
    "link_hits",
)
STATS = (
    "failed",
    "change",
    "change_n",
    "change_seams",
    "panels",
    "missing",
    "extras",
    "roster",
    "seams",
    "correct",
    "new",
    "lost",
    "linked",
    "link_hits",
    "withdrawn",
    "link_miss",
    "new_link",
    "lost_link",
    "drop_false",
    "add_false",
    "conflicts",
    "resolved",
    "supported",
    "both_kept",
    "source_lost",
    "endpoint_gone",
    "pending",
    "vacant",
    "wrong_flip",
)
LEVELS = {
    "order": ("sewn", 1),
    "kind": ("sewn", 2),
    "side": ("sewn", 3),
    "full": ("sewn", 4),
    "exact": ("exact", 1),
    "exact_full": ("exact", 4),
}


def unpack(plan):
    if "actions" not in plan:
        return {}, []
    sizes, pairs = src.named(plan)
    return sizes, src.normalize(
        sizes, [(*s, op) for s, op in zip(pairs, plan["operations"], strict=True)]
    )


def conflict_list(before, links):
    sizes, seams = before
    r = src.reflection(sizes, links)
    taken = {e for p in seams for e in p[:2]}
    pairs = {t[:2] for t in seams}
    conflicts = []
    for a, b, f, _ in seams:
        if a not in r or b not in r:
            continue
        x = draw.edge(r[a], r[b], f)
        if x[:2] not in pairs and set(x[:2]) & taken:
            conflicts.append(((a, b, f), x))
    return conflicts


def check_conflicts(initial, sizes, now, truth):
    out = Counter(conflicts=len(initial))
    taken = {t for a, b, _ in now for t in (a, b)}
    for key, (a, b, f) in initial:
        out["source_lost"] += int(key not in now)
        if (a, b, f) in now:
            out["resolved"] += 1
            out["supported"] += int((a, b, f) in truth)
            out["both_kept"] += int(key in now)
        elif any(i >= sizes.get(p, 0) for p, i in (a, b)):
            out["endpoint_gone"] += 1
        elif (a, b, 1 - f) in now:
            out["wrong_flip"] += 1
        elif a in taken or b in taken:
            out["pending"] += 1
        else:
            out["vacant"] += 1
    return out


def evaluate(items, sig, ref, rules):
    d, h, s, hist = items
    if not (
        d["input"][src.HEIGHT]
        == s["input"][src.HEIGHT]
        == hist["input"][src.HEIGHT]
        == sig[src.HEIGHT]
        and hist["input"][src.STUDY] == sig[src.STUDY]
        and d["rank"] == s["rank"] == h["rank"] == hist["rank"]
    ):
        raise ValueError("Archive mismatch")
    target = ordered.annotated(
        ordered.structure(json.loads(ref["geometry_text"])),
        truth=ordered.expected(*ordered.reference(ref)),
    )
    rings = {k: ordered.rings(target, k == "sewn") for k in ("sewn", "exact")}
    expected = {draw.edge(a, b, f) for a, (b, f, _) in target[1].items()}
    graph = base.graph(target)
    names = src.prior.fit.pairs(ref)
    parent = h["plans"]["height"]
    sizes0, rows0 = unpack(parent)
    initial = {tuple(p) for p in s["links"]}
    before = {x[:3] for x in rows0}
    conflicts = conflict_list((sizes0, rows0), initial)
    if len(conflicts) != hist["laws"]["height"]["conflict"]:
        raise ValueError("Wrong original conflicts")
    scores = {}
    cache = {}
    for m, plan in {"height": parent, **d["plans"]}.items():
        sizes, rows = unpack(plan)
        valid = int("actions" in plan)
        links = (
            initial
            if m == "height"
            else {tuple(rules[i][:2]) for i in plan.get("active", [])}
        )
        now = {x[:3] for x in rows}
        available = {(a, b) for a, b, n in rules if sizes.get(a) == n == sizes.get(b)}
        if not links <= available or (m == "height" and links != available):
            raise ValueError("Invalid link")
        z = check_conflicts(conflicts, sizes, now, expected)
        z.update(
            failed=1 - valid,
            change=int(sizes != sizes0 or now != before),
            change_n=int(len(sizes) != len(sizes0)),
            change_seams=int(now != before),
            panels=len(sizes),
            missing=len(target[0].keys() - sizes.keys()),
            extras=len(sizes.keys() - target[0].keys()),
            roster=int(target[0].keys() == sizes.keys()),
            seams=len(now),
            correct=len(now & expected),
            new=len((now - before) & expected),
            lost=len((before - now) & expected),
            linked=len(links),
            link_hits=len(links & names),
            withdrawn=len(available - links),
            link_miss=len(names - links),
            new_link=len((links - initial) & names),
            lost_link=len((initial - links) & names),
            drop_false=len(initial - links - names),
            add_false=len(links - initial - names),
        )
        if valid:
            key = base.compact([sizes, rows])
            if key not in cache:
                x = base.annotated(sizes, rows)
                u = {
                    k: int(ordered.match(ordered.rings(x, k == "sewn"), v))
                    for k, v in rings.items()
                }
                cache[key] = {**u, "graph": int(nx.is_isomorphic(base.graph(x), graph))}
            result = cache[key]
            if m == "height" and result != hist["scores"]["original"]:
                raise ValueError("Parent score drift")
            if (
                not result["graph"] >= int(result["sewn"] > 0)
                or result["exact"] > result["sewn"]
            ):
                raise ValueError("Invalid correspondence")
            z.update(
                graph=result["graph"],
                **{k: int(result[q] >= j) for k, (q, j) in LEVELS.items()},
            )
        scores[m] = {k: z[k] for k in (*STATS, "graph", *LEVELS)}
    return {**{k: hist[k] for k in ("group", "unseen", "novel")}, "scores": scores}


def tables(rows):
    overall = {}
    outcomes = []
    comparisons = []
    for g, n in base.base.SUPPORT.items():
        pop = [r for r in rows if g == "all" or r[g]]
        if len(pop) != n:
            raise ValueError("Wrong cohort")
        for m in ARMS:
            info = {"group": g, "arm": m, "n": n}
            overall[g, m] = {
                **info,
                **{
                    k: sum(r["scores"][m][k] for r in pop)
                    for k in ("graph", *LEVELS, "failed")
                },
            }
            outcomes.append(
                {**info, **{k: sum(r["scores"][m][k] for r in pop) for k in STATS}}
            )
        keys = [(a, b, k) for a, b in COMPARE for k in METRICS]
        delta = [
            [r["scores"][a][k] - r["scores"][b][k] for a, b, k in keys] for r in pop
        ]
        CI = cluster([r["group"] for r in pop], delta)
        for (a, b, k), v, ci in zip(keys, zip(*delta, strict=True), CI, strict=True):
            comparisons.append(
                {
                    "group": g,
                    "arm": a,
                    "control": b,
                    "metric": k,
                    "up": sum(x > 0 for x in v),
                    "down": sum(x < 0 for x in v),
                    **{t: ci[t] for t in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")},
                }
            )
    gate = []
    for a, b in COMPARE:

        def diff(g, k, x=a, y=b):
            return overall[g, x][k] - overall[g, y][k]

        i, j, e, f = (
            diff("all", "order"),
            diff("novel", "order"),
            diff("all", "exact"),
            diff("all", "full"),
        )
        gate.append(
            {
                "arm": a,
                "control": b,
                "order": i,
                "novel_order": j,
                "exact": e,
                "full": f,
                "qualifies": int((i >= 5 or j >= 2) and min(e, f) >= 0),
            }
        )
    return {
        "reflection_decoder_" + k + ".csv": v
        for k, v in (
            ("scores", list(overall.values())),
            ("changes", outcomes),
            ("pairs", comparisons),
            ("gate", gate),
        )
    }


def run(root, paired, refs, full, published):
    cfg = read(root / draw.STUDY / "protocol.json")
    old = read(root / base.STUDY / "protocol.json")
    if not (
        cfg["spec"] == digest(draw.SPEC)
        and cfg["code"] == digest(Path(draw.__file__))
        and cfg["paired"] == old["paired"] == digest(paired / "paired.json")
        and old["refs"] == digest(refs)
        and old["code"] == digest(Path(base.__file__))
    ):
        raise ValueError("Changed inputs")
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "paired": cfg["paired"],
        "refs": old["refs"],
        "archives": {
            draw.STUDY: "1fa5e31d999555bbd58f0b0bb71005bef5abe34ae4eeca8cd28dc22fceca288b",
            src.HEIGHT: draw.parent.CONTROL,
            src.STUDY: base.DRAW,
            base.STUDY: HISTORY,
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
        lambda i, items, sig: evaluate(items, sig, pop[i - 1], cfg["rules"]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
