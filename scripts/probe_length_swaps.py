"""Reference-assisted discrimination checks on sealed candidate lists."""

import argparse
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from boundary_bundles import encode
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_edge_budgets import SEAL, SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from probe_mate_length import curve
from rank_edge_budgets import penalty
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

from sewable.check.seamline import seam_line_residual

GRADE = "8c7ce6a2a47eac5298065cd75506f1ef6c68c590450d267f2ae9f089f741d58a"
LENGTHS = ("image", "mean", "shift", "reference")
RULES = ("request", "equal")


def matched(plan, masks):
    return {
        k for k, v in plan["budgets"].items() if tuple(v["mask"]) == masks.get((k,))
    }


def overlap(right, wrong, masks):
    shared = matched(
        right, {(k,): tuple(v["mask"]) for k, v in wrong["budgets"].items()}
    )
    actual = matched(right, masks) & shared
    a, b = ({pair(x, y) for x, y, _ in r["links"]} for r in (right, wrong))

    def subset(links, names):
        return {(x, y) for x, y in links if x[0] in names and y[0] in names}

    def ends(links):
        return {e for z in links for e in z}

    x, y = subset(a - b, shared), subset(b - a, shared)
    z = x | y
    return {
        "different": len(a ^ b),
        "common": len(z),
        "available": len(subset(z, actual)),
        "closed": int(len(x) >= 2 and ends(x) == ends(y)),
    }


def instruction(anchor, entry):
    kind, donor, value, _ = entry
    return 0 if kind == "seam_equal" else [kind, int(anchor != donor), value]


def loss(a, b, code):
    if min(a, b) > 0:
        return penalty(a, b, code)
    if min(a, b) < 0 or not all(map(math.isfinite, (a, b))):
        raise ValueError("Invalid reference length")
    # Exact zeros occur only in the reference. Extend the same residual continuously.
    if code == 0:
        r = abs(a - b)
    else:
        k, side, value = code
        r = seam_line_residual(k, b if side else a, a if side else b, value)
    return min(1.0, max(0.0, (r - 3.0) / 10.0))


def comparison(u, v, x, y, c, d):
    # Anchor u and x. The required operation stays attached to its anchor.
    direct = loss(u, v, c) + loss(x, y, d)
    crossed = loss(u, y, c) + loss(x, v, d)
    return 1 if crossed - direct > 1e-8 else -1 if direct - crossed > 1e-8 else 0


def swap(a, b, lens, truth):
    entries = truth[a], truth[b]
    out = []
    for i in (0, 1):
        u, v = a[i], a[1 - i]
        x, y = b[i], b[1 - i]
        c, d = instruction(u, entries[0]), instruction(x, entries[1])
        out.append(
            [
                [comparison(*vals, k, h) for k, h in ((c, d), (0, 0))]
                for vals in zip(lens[u], lens[v], lens[x], lens[y], strict=True)
            ]
        )
    return {"joins": [a, b], "unequal": int(bool(c or d)), "scores": out}


def evaluate(plan, grade, ref):
    obj = json.loads(ref["geometry_text"])
    _, seams = structure(obj)
    masks = encode({"panels": obj["panels"], "stitches": seams})
    truth = expected(*reference(ref))
    if set(truth) != {pair(a, b) for a, b, _ in seams}:
        raise ValueError("Different seam set")
    choices = plan["candidates"]
    scores = grade["candidates"]
    good, bad = (
        [i for i, s in enumerate(scores) if s["incidence"] == k] for k in (1, 0)
    )
    contrast = None
    if good and bad:
        a, b = (min(idx, key=lambda i: choices[i]["fine"]) for idx in (good, bad))
        contrast = dict(
            right=a,
            wrong=b,
            counts=1 - scores[b]["both"],
            **overlap(choices[a], choices[b], masks),
        )
    base = choices[0]
    keep = matched(base, masks)
    panels = {p["name"]: p for p in obj["panels"]}
    lens = {}
    for name in keep:
        item = base["budgets"][name]
        for i, vals in zip(
            [i for i, b in enumerate(item["mask"]) if b], item["lengths"], strict=True
        ):
            lens[name, i] = [*vals, float(curve(panels[name], i).length())]
    if len(lens) != sum(t["edges"] for t in grade["local"]):
        raise ValueError("Matched edge count changed")
    groups = defaultdict(list)
    for a, b in sorted(truth):
        if a[0] != b[0] and a in lens and b in lens:
            groups[a[0], b[0]].append((a, b))
    tests = [
        swap(a, b, lens, truth)
        for group in groups.values()
        for a, b in combinations(group, 2)
    ]
    return {
        "compare": contrast,
        "trials": tests,
        "ref": len(truth),
        "joins": sum(map(len, groups.values())),
        **{k: grade[k] for k in ("unseen", "novel")},
    }


def tables(rows):
    coverage = []
    comparisons = []
    for support, n in SUPPORT.items():
        g = [r for r in rows if support == "all" or r[support]]
        if len(g) != n:
            raise ValueError("Support changed")
        pairs = [r["compare"] for r in g if r["compare"]]
        coverage.append(
            dict(
                support=support,
                n=n,
                pairs=len(pairs),
                **{
                    k: sum(int(r[k] > 0) for r in pairs)
                    for k in ("counts", "different", "common", "available", "closed")
                },
                targets=sum(r["ref"] for r in g),
                eligible=sum(r["joins"] for r in g),
                designs=sum(bool(r["trials"]) for r in g),
                swaps=sum(len(r["trials"]) for r in g),
            )
        )
        for group, flag in (("all", None), ("plain", 0), ("directed", 1)):
            for i, label in enumerate(LENGTHS):
                for j, rule in enumerate(RULES):
                    strata = [
                        [
                            s[i][j]
                            for t in r["trials"]
                            if flag is None or t["unequal"] == flag
                            for s in t["scores"]
                        ]
                        for r in g
                    ]
                    vals = [x for vs in strata for x in vs]
                    if not vals:
                        continue
                    per = [sum(v) / len(v) for v in strata if v]
                    comparisons.append(
                        {
                            "support": support,
                            "group": group,
                            "feature": label,
                            "rule": rule,
                            "designs": len(per),
                            "trials": len(vals),
                            "win": vals.count(1),
                            "loss": vals.count(-1),
                            "tie": vals.count(0),
                            "design_ppm": round(1e6 * sum(per) / len(per)),
                        }
                    )
    return {"swap_length_coverage.csv": coverage, "swap_length_pairs.csv": comparisons}


def run(root, paired, refs, first, published):
    private(root)
    p = root / "edge_budget_plans"
    q = root / "edge_budget_grade"
    out = root / "swap_length_zero_grade"
    a, af = inputs(p, "all", "rank_edge_budgets")
    b, bf = inputs(q, "all", "grade_edge_budgets")
    if not (
        digest(p / "all/done.json") == SEAL
        and b["plans"] == SEAL
        and digest(q / "all/done.json") == GRADE
        and a["paired"] == digest(paired / "paired.json")
        and b["refs"] == digest(refs)
        and a["seam"] == digest(Path("sewable/check/seamline.py"))
    ):
        raise ValueError("Wrong study")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **b["helpers"],
            **signature(
                (
                    "grade_edge_budgets",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "compare_visible_repairs",
                    "boundary_bundles",
                )
            ),
        },
        "plans": SEAL,
        "grade": GRADE,
        "spec": digest(Path("docs/length-discrimination.md")),
    }
    if published:
        before, idx = inputs(out, "all", Path(__file__).stem)
        if before != meta:
            raise ValueError("Stale grades")
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        plan, grade = checked(p, af, i), checked(q, bf, i)
        if grade["input"][0] != af[name]:
            raise ValueError("Misaligned plans")
        r = {
            "rank": i,
            "input": [af[name], bf[name]],
            **evaluate(plan, grade, truth[i - 1]),
        }
        if published and checked(out, idx, i) != json.loads(
            json.dumps({**r, "source": digest(out / "protocol.json")})
        ):
            raise ValueError("Changed reference comparison")
        rows.append(r)
    t = {} if first else tables(rows)
    if published:
        for k, v in t.items():
            if (
                not render(v)
                == (Path("reports") / k).read_bytes()
                == (out / "all" / k).read_bytes()
            ):
                raise ValueError("Report mismatch")
        print("Verified proposal overlap and fixed-mask swap checks")
        return
    seal(out, meta, rows, first, t)
    for k in t:
        print(k, digest(out / "all" / k))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
