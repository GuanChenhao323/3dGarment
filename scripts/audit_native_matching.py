"""Optimistically reassign every sewing line on native drawings under finite movement."""

import argparse
from pathlib import Path

import networkx as nx
import numpy as np
from audit_edge_assignment import classify
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_forest_programs import batch
from draw_port_stream import checked
from edge_assignment_gap import inspect
from grade_typed_links import SUPPORT
from minimum_seam_radius import individual
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from program_relabeling import groups, incidence
from repeat_typed_grade import ALL
from resolve_program_symmetry import peel
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from shared_lengths import slopes
from typed_capacity import assign

from sewable.gen.stitch_program import compact, expand

SOURCES = {
    "forest_patterns": "draw_forest_programs",
    "forest_verification": "grade_forest_programs",
    "typed_capacity": "typed_capacity",
    "forest_number_grade": "grade_forest_amount",
    "typed_repeat_grade": "repeat_typed_grade",
}
ARMS = {"typed": ("original", "pair", "mode"), "marginal": ("m_mode",)}
FIRST = ("panels", "stitches", "graph", "limited", "panel", "edge", "tied", "complete")
TESTS = ("rotating", "fixed", "program", "rotating_joint", "fixed_joint")


def feasible(x, y, lower, upper, tol=3.00001):
    # A single donor length must allow the same receiver under both requests.
    a = max(x[0], (y[0] - tol) / upper)
    b = min(x[1], (y[1] + tol) / lower)
    return a <= b and (lower - upper) * a <= 2 * tol


def penalties(src, dst, mapping, limits, ops):
    kind, donor, value, length = dst
    low, high = slopes([kind, None, None, value])
    out = []
    for a, b in (src, src[::-1]):
        if mapping[a[0]] != donor[0]:
            continue
        xy = list(zip(limits[a], limits[b], strict=True))
        flags = [not feasible(x, y, low, high) for x, y in xy]
        for code in ops:
            good = agreement(kind, value, length, code[src], a).get("three", 0)
            if good:
                l, h = slopes(code[src])
                flags.extend(
                    [
                        False,
                        *(not feasible(x, y, max(low, l), min(high, h)) for x, y in xy),
                    ]
                )
            else:
                flags.extend([True] * 3)
        out.append(flags)
    return np.min(np.asarray(out, dtype=int), axis=0)


def mincost(c):
    if c.shape[:2] == (1, 1):
        return c[0, 0]
    return np.array([assign(x) for x in c.transpose(2, 0, 1)])


def bound(ops, truth, limits):
    if any(z.keys() != ops[0].keys() for z in ops):
        raise ValueError("Different connections")
    raw = incidence(ops[0])
    target = incidence(truth)
    src, leaves = peel(raw)
    dst, wanted = peel(target)
    left = groups(ops[0], {i: i for i in raw})
    right = groups(truth, {i: i for i in target})
    cache = {}

    def price(i, j, x, y):
        key = i, j, x, y
        if key not in cache:
            srcs = left[tuple(sorted((i, j)))]
            refs = right[tuple(sorted((x, y)))]
            if len(srcs) != len(refs):
                raise ValueError("Multiplicity")
            c = np.array(
                [
                    [penalties(u, truth[v], {i: x, j: y}, limits, ops) for v in refs]
                    for u in srcs
                ]
            )
            cache[key] = mincost(c)
        return cache[key]

    best = None
    matcher = nx.algorithms.isomorphism.MultiGraphMatcher(
        src, dst, node_match=lambda a, b: a["profile"] == b["profile"]
    )
    for f in matcher.isomorphisms_iter():
        total = np.zeros(2 + 3 * len(ops), dtype=int)
        for i, j in left:
            if i in f and j in f:
                total += price(i, j, f[i], f[j])
        for (i, n), a in leaves.items():
            b = wanted[f[i], n]
            total += mincost(np.array([[price(i, j, f[i], k) for k in b] for j in a]))
        best = total if best is None else np.minimum(best, total)
        if not best.any():
            break
    if best is None:
        return None
    rows = []
    for j in range(len(ops)):
        m, r, t = best[2 + 3 * j : 5 + 3 * j]
        if not (best[0] <= best[1] <= t and max(m, best[0]) <= r <= t):
            raise ValueError("Inconsistent motions")
        rows.append(
            dict(zip(TESTS, [*best[:2].tolist(), int(m), int(r), int(t)], strict=True))
        )
    return rows


def stage(top, full, details):
    if full:
        return "complete"
    for k in ("panels", "stitches"):
        if not top[k]:
            return k
    if not top["incidence"]:
        return "graph"
    return classify({**top, "complete": 0, "matched": details[0]}, details[1])


def audit(d, g, c, n, t, truth):
    gt = truth[0]
    wanted = expected(*truth)
    cache = {}
    runs = {}
    for s in ALL:
        a = {}
        for arm, names in ARMS.items():
            top = t["runs"][s]["scores"][arm]
            old = c["runs"][s][arm]
            scores = g["scores"][s]
            v = scores[names[0]]
            (j,) = {d["entries"][d["runs"][s][m]]["draft"] for m in names}
            if not v["valid"] or any(
                scores[m]["matched"] != v["matched"] for m in names
            ):
                raise ValueError("Missing projection")
            data = cache.setdefault(j, {})
            obj = d["drawings"][j]["geometry"]
            if top["stitches"] != int(len(obj["stitches"]) == len(wanted)) or top[
                "panels"
            ] != int(len(obj["panels"]) == len(gt.panels)):
                raise ValueError("Wrong counts")
            if old["mapped"] and "p" not in data:
                p = parse_output(compact(obj), "geometry")[0]
                data["p"] = p
                data["limits"] = {
                    tuple(k): individual(p.edge(tuple(k)), 10)
                    for st in p.stitches
                    for k in (st.a, st.b)
                }
            if top["incidence"] and not v["complete"] and "detail" not in data:
                data["detail"] = inspect(data["p"], gt)
            proof = data.get("detail")
            reason = stage(top, v["complete"], (v["matched"], proof))
            keys = [d["runs"][s][m] for m in names]
            if old["mapped"]:
                need = sorted(set(keys) - data.keys())
                if need:
                    ops = [
                        {
                            pair(*op[1:3]): op
                            for op in expand(obj, d["entries"][k]["rules"])
                        }
                        for k in need
                    ]
                    outcome = bound(ops, wanted, data["limits"])
                    if outcome is None:
                        raise ValueError("Lost map")
                    data.update(zip(need, outcome, strict=True))
            metrics = {}
            for k, m in zip(keys, names, strict=True):
                edits = data.get(k)
                yes = {
                    name: int(edits is not None and not edits[name]) for name in TESTS
                }
                base = (
                    n["runs"][s]["scores"]["pair"]["possible"]
                    if m == "pair"
                    else old["operations_three" if m == "original" else "mode_three"]
                )
                if (
                    yes["program"] != base
                    or scores[m]["joint"] > yes["fixed_joint"]
                    or scores[m]["full_rule"] > base
                    or scores[m]["directed"] > yes["fixed"]
                ):
                    raise ValueError("Excluded witnessed success or different program")
                metrics[m] = {
                    "edits": edits,
                    "eligible": yes,
                    "joint": scores[m]["joint"],
                }
            a[arm] = {
                "reason": reason,
                "mapped": old["mapped"],
                "oriented": top["oriented"],
                "exact": top["exact"],
                "proof": proof,
                "methods": metrics,
            }
        runs[s] = a
    return {"runs": runs, "unseen": g["unseen"], "novel": g["novel"]}


def tables(rows, first):
    reasons = []
    tests = []
    unique = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Denominator")
        if not g:
            continue
        for arm, names in ARMS.items():
            for s in ALL:
                sel = [r["runs"][s][arm] for r in g]
                key = {"support": tag, "n": len(g), "arm": arm, "seed": s}
                counts = {k: sum(z["reason"] == k for z in sel) for k in FIRST}
                if sum(counts.values()) != len(sel):
                    raise ValueError("Not a partition")
                reasons.append(
                    {
                        **key,
                        **counts,
                        "mapped": sum(z["mapped"] for z in sel),
                        "miss_exact": sum(
                            z["exact"] for z in sel if z["reason"] != "complete"
                        ),
                        "miss_order": sum(
                            z["oriented"] for z in sel if z["reason"] != "complete"
                        ),
                    }
                )
                for m in names:
                    for part in ("complete", "miss", "exact_miss"):
                        group = [
                            z["methods"][m]
                            for z in sel
                            if (part == "complete") == (z["reason"] == "complete")
                            and (part != "exact_miss" or z["exact"])
                        ]
                        tests.append(
                            {
                                **key,
                                "method": m,
                                "part": part,
                                "cases": len(group),
                                "joint": sum(q["joint"] for q in group),
                                **{
                                    k: sum(q["eligible"][k] for q in group)
                                    for k in TESTS
                                },
                            }
                        )
            for which in (
                [("original",), ("pair",), ("original", "pair"), ("mode",)]
                if arm == "typed"
                else [names]
            ):
                sums = dict.fromkeys(("missing", "mapped", *TESTS), 0)
                for r in g:
                    incomplete = [
                        v[arm]
                        for v in r["runs"].values()
                        if v[arm]["reason"] != "complete"
                    ]
                    sums["missing"] += int(bool(incomplete))
                    sums["mapped"] += int(any(z["mapped"] for z in incomplete))
                    for k in TESTS:
                        sums[k] += int(
                            any(
                                z["methods"][m]["eligible"][k]
                                for z in incomplete
                                for m in which
                            )
                        )
                unique.append(
                    {"support": tag, "n": len(g), "method": "_".join(which), **sums}
                )
    return {
        "nativemap_first.csv": reasons,
        "nativemap_tests.csv": tests,
        "nativemap_unique.csv": unique,
    }


def run(root, paired, refs, first, published, replay):
    private(root)
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    spec = digest(Path("docs/native-matching.md"))
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *SOURCES.values(),
                "audit_edge_assignment",
                "edge_assignment_gap",
                "score_rule_recovery",
                "program_relabeling",
                "resolve_program_symmetry",
                "minimum_seam_radius",
                "shared_lengths",
                "direct_gather_mode",
                "match_witness",
            )
        ),
        "paired": digest(paired / "paired.json"),
        "refs": digest(refs),
        "origin": hashes,
        "plan": spec,
    }
    d, v, c, n, t = [m for m, _ in src.values()]
    if not (
        v["paired"] == meta["paired"] == c["paired"] == n["paired"] == d["paired"]
        and v["refs"] == c["refs"] == n["refs"] == meta["refs"]
        and v["prior"] == hashes["forest_number_grade"]
        and c["origin"]["typed_repeat_grade"] == hashes["typed_repeat_grade"]
        and c["origin"]["typed_repeat_draw"]
        == t["predictions"]
        == d["origin"]["typed_repeat_draw"]
        and c["origin"]["typed_draw"] == d["origin"]["typed_draw"]
    ):
        raise ValueError("Different input archives")
    truth = cohort(paired, refs)

    def read_case(i):
        name = f"case_{i:03d}.json"
        h = [f[name] for _, f in src.values()]
        rows = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if (
            rows[1]["input"] != [h[0], h[3]]
            or rows[2]["input"]["typed_repeat_grade"] != h[4]
        ):
            raise ValueError("Different designs")
        return {"input": h, **audit(*rows, reference(truth[i - 1]))}

    out = root / "native_maps_v2"
    part = "first" if first else "all"
    if not published:
        batch(out, meta, first, read_case, replay)
    m, idx = inputs(out, part, Path(__file__).stem)
    if meta != m:
        raise ValueError("Protocol drift")
    rows = []
    for i in PILOT if first else range(1, 501):
        row = checked(out, idx, i)
        if row["input"] != [f[f"case_{i:03d}.json"] for _, f in src.values()]:
            raise ValueError("Changed row")
        rows.append(row)
    tables_out = tables(rows, first)
    summary = root / "native_map_summary_v2"
    summary.mkdir(exist_ok=True)
    record_json(summary / "protocol.json", meta)
    if not published and not replay:
        finish(summary, part, {"source": digest(out / part / "done.json")}, tables_out)
    _, receipt = inputs(summary, part, Path(__file__).stem)
    if receipt["source"] != digest(out / part / "done.json"):
        raise ValueError("Different run")
    for k, v in tables_out.items():
        p = summary / part / k
        if (
            render(v) != p.read_bytes()
            or (published or replay)
            and render(v) != Path("reports", k).read_bytes()
        ):
            raise ValueError("Changed result")
        print(k, digest(p))
    print(digest(summary / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published", "replay"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
