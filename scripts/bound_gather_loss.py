"""Trace lost gather addresses and bound re-pairing on the two autonomous drawings."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_program_peers import LOOK
from paired_controls import references
from paired_program_peers import archive
from predict_stitch_program import digest
from score_rule_recovery import expected
from score_stitch_program import ERRORS, parse_output, reference
from seam_fragments import signature
from select_by_draft import predictions
from summarize_contact_swap import LOCK

from sewable.eval.metrics import match_edges, match_panels

PLAN = Path("docs/gather-loss.md")
ORDER = "6758e43a0b9c3c1fb9fae7b141291d2d17eb56eb23f0792f613155ccbd76a0cf"
ARMS = ("program", "geometry")
FAIL = ("rejected", "panel", "edge", "both_free", "one_free", "elsewhere", "recovered")
STEPS = ("complete", "partners", "positions", "count", "panels")
MORE = (
    "any_panels",
    "capacity",
    "one_extra",
    "two_extra",
    "gather_edges",
    "gather_pairs",
)


def deficit(need, slots):
    if len(need) > len(slots):
        return None
    supply = sorted(slots, reverse=True)
    return sum(max(0, d - supply[i]) for i, d in enumerate(sorted(need, reverse=True)))


def evaluate_map(labels, panels, edges, pairs, capacities):
    needed = {x for k in labels for x in k}
    occupied = {x for k in pairs for x in k}
    if len(needed) != 2 * len(labels) or len(occupied) != 2 * len(pairs):
        raise ValueError("Reused boundary edge")
    demand = Counter(k[0] for k in needed)
    more = deficit(list(demand.values()), capacities)
    groups = {}
    for a, b in labels:
        if a[0] not in panels or b[0] not in panels:
            reason = "panel"
        elif a not in edges or b not in edges:
            reason = "edge"
        elif pair(edges[a], edges[b]) in pairs:
            reason = "recovered"
        else:
            reason = ("both_free", "one_free", "elsewhere")[
                int(edges[a] in occupied) + int(edges[b] in occupied)
            ]
        groups[a, b] = reason
    hit = sum(v == "recovered" for v in groups.values())
    same = len(pairs) == len(labels)
    ok = needed <= edges.keys()
    result = {
        "complete": int(hit == len(labels) and same),
        "partners": int(ok and {edges[k] for k in needed} == occupied),
        "positions": int(ok and same),
        "count": int(ok),
        "panels": int(demand.keys() <= panels),
        "any_panels": int(more is not None),
        "capacity": int(more == 0),
        "one_extra": int(more is not None and more <= 1),
        "two_extra": int(more is not None and more <= 2),
    }
    if (
        sorted(result[k] for k in STEPS) != [result[k] for k in STEPS]
        or result["count"] > result["capacity"]
    ):
        raise ValueError("Invalid nesting")
    return groups, result, more


def measure(text, arm, target, labels, active, old):
    grade = old["results"][arm + "_equal"]
    try:
        p = parse_output(text, arm)[0]
    except ERRORS:
        if not grade["generation_rejected"]:
            raise ValueError("Changed rejection")
        return {
            "stages": dict.fromkeys((*STEPS, *MORE), 0),
            "fail": ["rejected"] * len(active),
            "extra": None,
        }
    panels = set()
    edges = {}
    for k, j, _ in match_panels(p, target)["pairs"]:
        panels.add(j)
        for u, v in match_edges(p.panels[k], target.panels[j]).items():
            edges[j, v] = (k, u)
    pairs = {pair(s.a, s.b) for s in p.stitches}
    groups, result, more = evaluate_map(
        labels, panels, edges, pairs, [len(v.edges) for v in p.panels.values()]
    )
    links = old["proof"][arm]["initial"]
    for s, link in zip(p.stitches, links, strict=True):
        if link["gt"] is not None:
            a, b = map(tuple, link["gt"])
            if (
                edges[a] != tuple(s.a)
                or edges[b] != tuple(s.b)
                or groups[pair(a, b)] != "recovered"
            ):
                raise ValueError("Changed reference map")
    if (
        sum(v == "recovered" for v in groups.values()) != grade["matched"]
        or grade["complete"] != result["complete"]
    ):
        raise ValueError("Changed match")
    fail = [groups[k] for k in active]
    result["gather_edges"] = int(
        bool(active) and not any(v in ("panel", "edge") for v in fail)
    )
    result["gather_pairs"] = int(bool(active) and all(v == "recovered" for v in fail))
    return {"stages": result, "fail": fail, "extra": more}


def tables(rows):
    summary = []
    missing = []
    for key, n in (("all", 500), ("nonmodal", 303), ("novel", 42), ("missing", 220)):
        seq = [r for r in rows if key == "all" or r[key]]
        if len(seq) != n:
            raise ValueError("Subset changed")
        for arm in (*ARMS, "either"):
            allowed = ARMS if arm == "either" else (arm,)
            counts = {
                k: sum(max(r[m]["stages"][k] for m in allowed) for r in seq)
                for k in (*STEPS, *MORE)
            }
            summary.append({"support": key, "arm": arm, "n": n, **counts})
            if arm == "either":
                continue
            for side in ("all", "same", "between"):
                bins = []
                for r in seq:
                    bins.append(
                        Counter(
                            v
                            for flag, v in zip(r["sides"], r[arm]["fail"], strict=True)
                            if side in ("all", flag)
                        )
                    )
                missing.append(
                    {
                        "support": key,
                        "arm": arm,
                        "scope": side,
                        "total": sum(sum(c.values()) for c in bins),
                        **{k: sum(c[k] for c in bins) for k in FAIL},
                        **{k + "_designs": sum(c[k] > 0 for c in bins) for k in FAIL},
                    }
                )
    if missing[0]["total"] != 2463 or missing[0]["recovered"] != 675:
        raise ValueError("Different gathered seams")
    a = next(x for x in summary if x["support"] == "nonmodal" and x["arm"] == "either")
    partner = a["partners"] - a["complete"]
    count = a["count"] - a["complete"]
    return {
        "gather_loss_seams.csv": missing,
        "gather_loss_stages.csv": summary,
        "gather_loss_decision.csv": [
            {
                "partner_gain": partner,
                "count_gain": count,
                "transfer": int(partner < 10 <= count),
            }
        ],
    }


def run(val, refs, lookup, root, first, published):
    info, texts = predictions(val)
    paths = [
        (lookup, "grade_stitch_addresses", LOOK),
        (root / "contact_grade", "grade_contact_swap", LOCK),
        (root / "gather_order_grade", "grade_gather_order", ORDER),
    ]
    files = []
    helpers = {}
    for path, code, h in paths:
        meta, f = inputs(path, "all", code)
        if digest(path / "all/done.json") != h or digest(refs) != meta["refs"]:
            raise ValueError("Changed cohort")
        files.append(f)
        helpers.update(meta["helpers"])
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "sources": [h for _, _, h in paths],
        "helpers": {
            **helpers,
            **signature(
                tuple(c for _, c, _ in paths)
                + ("select_by_draft", "summarize_contact_swap", "score_rule_recovery")
            ),
        },
        "metrics": digest(Path("sewable/eval/metrics.py")),
    }
    out = root / "gather_loss_grade"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, f, i) for i in range(1, 501)]
        if stamp != prev or any(
            r["input"] != [x[f"case_{i:03d}.json"] for x in files]
            for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Archive drift")
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Verified structural bounds")
        return
    cases = info["cases"]
    refs_by_id = references(cases[:8] if first else cases, "val", refs)

    def evaluate(i, name):
        old, c, z = [
            checked(path, f, i) for (path, _, _), f in zip(paths, files, strict=True)
        ]
        sig = [f[name] for f in files]
        if (
            c["input"][-1] != sig[0]
            or z["input"][1] != sig[0]
            or z["nonmodal"] != c["nonmodal"]
        ):
            raise ValueError("Rank drift")
        target, graph = reference(refs_by_id[cases[i - 1]["garment_id"]])
        labels = expected(target, graph)
        active = [
            k
            for k, (t, _, v, _) in labels.items()
            if t == "gather" and abs(v - 1.1) > 1e-6
        ]
        data = {
            arm: measure(texts[arm][i - 1], arm, target, labels, active, old)
            for arm in ARMS
        }
        if len(active) != z["totals"].get("nonmodal", 0) or data["program"][
            "fail"
        ].count("recovered") != z["totals"].get("other", 0):
            raise ValueError("Gather drift")
        return {
            "input": sig,
            **{k: c[k] for k in ("nonmodal", "missing", "novel")},
            "sides": ["same" if a[0] == b[0] else "between" for a, b in active],
            **data,
        }

    rows = archive(out, stamp, first, evaluate, tables)
    if not first:
        for k in tables(rows):
            print(k, digest(out / "all" / k))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "lookup", "root"):
        ap.add_argument(k, type=Path)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(ap.parse_args()))
