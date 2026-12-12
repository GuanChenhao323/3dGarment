"""Paired secondary outcomes for rule supervision crossed with serialization order."""

import json
from collections import Counter

from edge_program import ARMS, ORDERS
from score_stitch_program import METHODS, parse_output
from seam_reach import impossible
from solve_local_seam_graph import residual, solve_local
from stitch_topology import contour_key, decoded

from sewable.gen.stitch_program import compact

BINARY = (
    "parsed",
    "exact",
    "complete",
    "eligible",
    "ceiling",
    "raw",
    "equal",
    "declared",
    "deployed",
    "deployed_t2",
)


def measure(order, arm, data, trace, gt):
    """Recompute from unrounded predictions. Never use the model's operations for grading."""
    rows = {r["method"]: r for r in data}
    if len(data) != len(rows) or set(rows) != set(METHODS[arm]):
        raise ValueError("Incomplete method table")
    rank = rows["raw"]["rank"]
    if any(r["rank"] != rank or r["arm"] != arm for r in data):
        raise ValueError("Mixed ranks or arms")
    deployed = "predicted" if arm == "program" else "equal"
    row = {
        "rank": rank,
        "order": order,
        "arm": arm,
        **dict.fromkeys(BINARY, 0),
        "matched": 0,
        "over": 0,
        "blocked": 0,
    }
    if rows["raw"]["status"] == "generation_rejected":
        if trace["arms"] or any(r["t2"] for r in data):
            raise ValueError("Rejected output scored")
        return row
    p = parse_output(trace["compiled"], arm)[0]
    ops = trace["arms"]["declared"]["operations"]
    if len(ops) != rows["raw"]["matched"]:
        raise ValueError("Mismatched independent declarations")
    try:
        exact = int(contour_key(*decoded(p)) == contour_key(*decoded(gt)))
    except ValueError:
        exact = 0
    complete = int(len(ops) == len(gt.stitches) == len(p.stitches) > 0)
    if rows["raw"]["complete"] != complete:
        raise ValueError("Changed completeness")
    blocked = impossible(p, ops)
    row.update(
        parsed=1,
        exact=exact,
        complete=complete,
        eligible=exact * complete,
        ceiling=int(exact and complete and not blocked),
        matched=len(ops),
        blocked=len(blocked),
        over=sum(residual(p, op) > 3 for op in ops),
        deployed_t2=rows[deployed]["t2"],
    )
    for m, r in rows.items():
        if r["status"] not in ("ok", "no_match"):
            continue
        evidence = trace["arms"][m]
        plan = evidence["operations"]
        q = solve_local(p, plan) if plan else p
        if json.loads(compact(q.to_json())) != evidence["pattern"]:
            raise ValueError("Full precision replay failed")
        bad = {i for i, op in enumerate(ops) if residual(q, op) > 3}
        if not blocked.issubset(bad):
            raise ValueError("Impossible seam marked repaired")
        passed = int(row["eligible"] and not bad)
        if m != "predicted":
            row[m] = passed
        if m == deployed:
            row["deployed"] = passed
    return row


def summarize(rows, n):
    tab = {(r["rank"], r["order"], r["arm"]): r for r in rows}
    if (
        n <= 0
        or len(rows) != len(tab)
        or set(tab)
        != {(i, o, a) for i in range(1, n + 1) for o in ORDERS for a in ARMS}
    ):
        raise ValueError("Expected a full paired factorial")
    totals = {}
    for o in ORDERS:
        for a in ARMS:
            group = [tab[i, o, a] for i in range(1, n + 1)]
            totals[o + "_" + a] = {
                k: sum(r[k] for r in group)
                for k in (*BINARY, "matched", "over", "blocked")
            }
    paired = {}
    for k in BINARY:

        def contrast(i, o, metric=k):
            return tab[i, o, "program"][metric] - tab[i, o, "geometry"][metric]

        delta = {o: [contrast(i, o) for i in range(1, n + 1)] for o in ORDERS}
        diff = [
            a - b
            for a, b in zip(delta["links_first"], delta["shapes_first"], strict=True)
        ]
        paired[k] = {
            o: {"gains": v.count(1), "losses": v.count(-1)} for o, v in delta.items()
        }
        paired[k]["interaction_counts"] = {
            str(t): v for t, v in sorted(Counter(diff).items())
        }
        paired[k]["interaction_pp"] = 100 * sum(diff) / n
    return {"n": n, "totals": totals, "paired": paired}
