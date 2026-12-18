"""Minimize the number of true counts needed to rule out cheaper structural plans."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

from audit_paired_counts import analyze
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_caption_blocks import sparse
from plan_conditional_links import private
from plan_known_counts import Constrained, score, sources
from plan_paired_counts import KNOWN
from predict_stitch_program import digest, record_json
from probe_design_cues import counts
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure

from sewable.gen.stitch_program import compact

PAIRED = "6e0f312366625b3b94d94f352d5b18f3b75e03b0a01c380dac9652facba79bed"
SPEC = Path("docs/minimum-counts.md")
EPS = 1.0e-5
LIMIT = 64


def minimum(groups):
    # Every cover must take some member of the first edge.
    family = []
    for g in sorted(set(map(frozenset, groups)), key=lambda s: (len(s), sorted(s))):
        if not g:
            raise ValueError("Cheaper solution survives all measurements")
        if not any(h <= g for h in family):
            family.append(g)

    @lru_cache(None)
    def solve(edges):
        if not edges:
            return ()

        def branch(j):
            tail = solve(tuple(h for h in edges if j not in h))
            return tuple(sorted((j, *tail)))

        return min((branch(k) for k in sorted(edges[0])), key=lambda t: (len(t), t))

    return solve(tuple(family))


def bound(cuts, width):
    return minimum({i // width for i in g} for g in cuts)


def verify_plan(model, obj, plan, y):
    trial = model.unpack(model.offsets[:-1] + plan["picks"], *obj)
    if trial != plan:
        raise ValueError("Cost or action discrepancy")
    z = counts(sparse(model.table, trial))
    return [i for i, (a, b) in enumerate(zip(y, z, strict=True)) if a != b]


def optimize(model, obj, y, full, prior, width, t, previous):
    cuts = [x for x in prior]
    calls = []
    best = full["fine"]
    for it in range(LIMIT):
        subset = bound(cuts, width)
        ids = tuple(width * j + a for j in subset for a in range(width))
        if not ids:
            raise ValueError("Expected cheaper base")
        if previous is not None and it + 1 < len(previous["calls"]):
            trial = previous["calls"][it]["plan"]
        else:
            trial = model.fixed(obj, ids, y)
        item = {"subset": subset, "plan": trial}
        calls.append(item)
        if "failure" in trial:
            if trial["failure"] == "infeasible":
                raise ValueError("Lost feasible assignment")
            return {"calls": calls, "reason": trial["failure"], "lower": len(subset)}
        gap = best - trial["fine"]
        wrong = verify_plan(model, obj, trial, y)
        if gap < -EPS or set(ids).intersection(wrong):
            raise ValueError("Invalid subset solution")
        if gap <= EPS:
            grade = score(trial, t, full["actions"])
            return {
                "calls": calls,
                "reason": "certified",
                "lower": len(subset),
                "gap": gap,
                "same": int(trial["picks"] == full["picks"]),
                "graph": grade["incidence"],
                "exact": grade["exact"],
            }
        if not wrong or any(set(x) <= set(wrong) for x in cuts):
            raise ValueError("Non-separating competitor")
        cuts.append(wrong)
    return {"calls": calls, "reason": "cap", "lower": len(bound(cuts, width))}


def examine(src, old, pair, t, model, prev):
    obj = model.costs(src["joint"])
    y = pair["answers"]
    full = old["assignments"]["all"]
    if (
        verify_plan(model, obj, full, y)
        or not score(full, t, full["actions"])["incidence"]
    ):
        raise ValueError("No full solution")
    baseline = model.unpack(model.offsets[:-1] + src["plans"]["joint"]["picks"], *obj)
    prior = {}
    for name, plan in [
        ("joint", baseline),
        *old["assignments"].items(),
        *(("pair_" + k, v) for k, v in pair["new"].items()),
    ]:
        if plan["fine"] < full["fine"] - EPS:
            prior[name] = verify_plan(model, obj, plan, y)
    result = {}
    for mode, width in (("individual", 1), ("regional", 4)):
        result[mode] = optimize(
            model,
            obj,
            y,
            full,
            prior.values(),
            width,
            t,
            None if prev is None else prev[mode],
        )
    if all(v["reason"] == "certified" for v in result.values()) and not (
        result["regional"]["lower"]
        <= result["individual"]["lower"]
        <= 4 * result["regional"]["lower"]
    ):
        raise ValueError("Inconsistent grouping")
    return dict(best=full["fine"], prior=prior, **result)


def tables(rows):
    out = []
    for mode in ("individual", "regional"):
        vals = [r[mode] for r in rows]
        for size in sorted({v["lower"] for v in vals}):
            g = [v for v in vals if v["lower"] == size]
            out.append(
                dict(
                    mode=mode,
                    lower=size,
                    n=len(g),
                    certified=sum(v["reason"] == "certified" for v in g),
                    calls=sum(len(v["calls"]) for v in g),
                    **{
                        k: sum(v.get(k, 0) for v in g)
                        for k in ("same", "graph", "exact")
                    },
                )
            )
    return {"minimum_sizes.csv": out}


def run(root, paired, refs, first, published):
    private(root)
    p, _, _, _, f, _, _, vocab = sources(root)
    q = root / "known_counts"
    z = root / "paired_counts"
    out = root / "minimum_counts"
    m, g = inputs(q, "all", "plan_known_counts")
    a, h = inputs(z, "all", "plan_paired_counts")
    if not (
        digest(z / "all/done.json") == PAIRED
        and a["plans"] == digest(q / "all/done.json") == KNOWN
        and m["refs"] == digest(refs)
        and inputs(p, "all", "plan_silent_caption")[0]["paired"]
        == digest(paired / "paired.json")
    ):
        raise ValueError("Wrong evidence")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **a["helpers"],
            **signature(
                (
                    "audit_paired_counts",
                    "plan_paired_counts",
                    "check_plan_evidence",
                    "score_coupled_images",
                )
            ),
        },
        "pairs": PAIRED,
        "spec": digest(SPEC),
    }
    if published:
        old, saved = inputs(out, "all", Path(__file__).stem)
        if old != meta:
            raise ValueError("Different protocol")
    else:
        saved = {}
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    model = Constrained(vocab)
    truth = cohort(paired, refs)
    rows = []
    for i in range(1, 501):
        name = f"case_{i:03d}.json"
        if name not in h:
            continue
        pair = checked(z, h, i)
        if not analyze(pair)["all_only"]:
            continue
        if pair["input"][:2] != [f[name], g[name]]:
            raise ValueError("Changed rank")
        prev = checked(out, saved, i) if published else None
        v = examine(
            checked(p, f, i),
            checked(q, g, i),
            pair,
            structure(json.loads(truth[i - 1]["geometry_text"])),
            model,
            prev,
        )
        r = json.loads(
            compact(
                dict(
                    rank=i,
                    input=[f[name], g[name], h[name]],
                    source=digest(out / "protocol.json"),
                    **v,
                )
            )
        )
        if (prev is not None and r != prev) or (
            not rows and pilot and checked(out, pilot, i) != r
        ):
            raise ValueError("Changed replay")
        if not published:
            record_json(out / name, r)
            saved[name] = digest(out / name)
        rows.append(r)
        if first:
            break
    if len(rows) != (1 if first else 7):
        raise ValueError("Changed cohort")
    reports = {} if first else tables(rows)
    part = "first" if first else "all"
    if not published:
        finish(out, part, saved, reports)
    for k, v in reports.items():
        if (
            published
            and not render(v)
            == (Path("reports") / k).read_bytes()
            == (out / "all" / k).read_bytes()
        ):
            raise ValueError("Bad report")
        print(k, digest(out / part / k), render(v).decode())
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
