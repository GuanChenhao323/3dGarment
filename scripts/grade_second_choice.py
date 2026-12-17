"""Grade frozen menu policies and distinguish reachable novel graphs from actual hits."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_typed_links import METRICS, SUPPORT, diagnostic
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from repeated_coverage import SOURCE as REPEATS
from required_choices import SOURCE as COVER
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from second_choice import METHODS
from stitch_topology import structure
from summarize_visual_mates import interval

PAIRINGS = (("bottleneck", "sum"), ("sum", "restricted"))
PAIRED = ("both", "incidence", "oriented", "exact", "full_rule")
SIZES = {**SUPPORT, "added": 12, "missing": 28}


def evaluate(pred, prior, cover, ref):
    target = structure(json.loads(ref["geometry_text"]))
    truth = expected(*reference(ref))
    scores = {}
    tags = ["all"]
    if prior["unseen"]:
        tags.append("unseen")
    if prior["novel"]:
        tags.append("novel")
        if cover["missing"]:
            tags.append("missing")
        if (
            cover["summary"]["top_two"]["incidence"] == 1
            and cover["summary"]["top_one"]["incidence"] == 0
        ):
            tags.append("added")
    for method in METHODS:
        v = pred["plans"][method]
        raw = compare(shape(v["actions"]) if "actions" in v else None, target)
        rules = diagnostic(v, truth)
        s = {k: raw[k] for k in METRICS}
        s.update(
            extra=v.get("extra", 0),
            used=int(v.get("extra", 0) > 0),
            new=v.get("new", 0),
            match=rules["operations"]["match"],
            hits=rules["operations"]["three"],
            mode_hits=rules["mode"]["three"],
            full_rule=rules["operations"]["full_rule"],
            mode_full=rules["mode"]["full_rule"],
        )
        if method == "restricted" and s["used"]:
            raise ValueError("Expanded option leaked")
        if cover:
            bound = cover["summary"]["top_two" if s["used"] else "top_one"]
            if any(s[k] > bound[k] for k in ("both", "incidence", "exact")):
                raise ValueError("Invalid feasibility result")
        scores[method] = s
    return {
        "scores": scores,
        "tags": tags,
        "group": prior["group"],
        "extra_solve": int(
            pred["plans"]["bottleneck"].get("maximum")
            != pred["plans"]["sum"].get("maximum")
        ),
    }


def gate(scores, pairs, m, c):
    def val(s, k):
        g = {r["method"]: r for r in scores if r["support"] == s}
        return g[m][k] - g[c][k]

    graph = val("novel", "incidence")
    order = val("novel", "oriented")
    exact = val("all", "exact")
    (primary,) = [
        r
        for r in pairs
        if r["method"] == m
        and r["control"] == c
        and r["metric"] == "incidence"
        and r["support"] == "all"
    ]
    return {
        "method": m,
        "control": c,
        "novel_change": graph,
        "order_change": order,
        "exact_change": exact,
        "draw": int(graph >= 3 and order > 0 and exact >= -5),
        "positive": int(min(primary["lo_ppm"], primary["graph_lo"]) > 0),
    }


def tables(rows):
    scores = []
    pairs = []
    for tag, n in SIZES.items():
        g = [r for r in rows if tag in r["tags"]]
        if len(rows) == 500 and len(g) != n:
            raise ValueError("Bad denominator")
        if not g:
            continue
        for k in METHODS:
            a = [r["scores"][k] for r in g]
            scores.append(
                {
                    "support": tag,
                    "method": k,
                    "n": len(g),
                    **{j: sum(v[j] for v in a) for j in a[0]},
                    "extra_solve": sum(r["extra_solve"] for r in g)
                    if k == "bottleneck"
                    else 0,
                }
            )
        if len(rows) != 500:
            continue
        for m, c in PAIRINGS:
            z = np.array(
                [[r["scores"][m][k] - r["scores"][c][k] for k in PAIRED] for r in g]
            )
            pooled = cluster([r["group"] for r in g], z)
            for k, col, t, (avg, lo, hi) in zip(
                PAIRED, z.T, pooled, interval(z), strict=True
            ):
                if avg != t["delta_ppm"]:
                    raise ValueError("Inconsistent effect")
                pairs.append(
                    {
                        "support": tag,
                        "method": m,
                        "control": c,
                        "metric": k,
                        "n": len(g),
                        "gain": int(sum(col > 0)),
                        "loss": int(sum(col < 0)),
                        "delta_ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                        "groups": t["groups"],
                        "graph_lo": t["lo_ppm"],
                        "graph_hi": t["hi_ppm"],
                    }
                )
    result = {"second_scores.csv": scores}
    if pairs:
        result.update(
            {
                "second_pairs.csv": pairs,
                "second_gates.csv": [gate(scores, pairs, m, c) for m, c in PAIRINGS],
            }
        )
    return result


def run(root, paired, refs, first, published):
    private(root)
    src = [
        root / k for k in ("second_choice", "typed_repeat_grade", "local_recombination")
    ]
    names = ("second_choice", "repeat_typed_grade", "measure_recombination")
    inputs_ = [inputs(p, "all", s) for p, s in zip(src, names, strict=True)]
    (a, ai), (b, bi), (c, ci) = inputs_
    hashes = [digest(p / "all/done.json") for p in src]
    if not (
        a["plan"] == digest(Path("docs/second-choice.md"))
        and hashes[1:] == [REPEATS, COVER]
        and a["sources"][1] == b["predictions"]
        and a["sources"][2] == c["inputs"]
        and a["paired"] == digest(paired / "paired.json")
        and c["refs"] == digest(refs)
    ):
        raise ValueError("Different cohort")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **c["helpers"],
            **signature((*names, "required_choices", "repeated_coverage")),
        },
        "archives": hashes,
        "plan": a["plan"],
    }
    out = root / "second_grade"
    if published:
        m, f = inputs(out, "all", Path(__file__).stem)
        if m != stamp:
            raise ValueError("Stale grade")
        for name, t in tables([checked(out, f, i) for i in range(1, 501)]).items():
            if (
                render(t) != (out / "all" / name).read_bytes()
                or render(t) != (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Stale results")
        print("Verified blinded selections")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        pred = checked(src[0], ai, i)
        old = checked(src[1], bi, i)
        bound = checked(src[2], ci, i) if old["novel"] else None
        if pred["input"][1] != old["input"][0] or (
            bound and bound["input"][0] != pred["input"][2]
        ):
            raise ValueError("Wrong rank")
        rows.append(
            {
                "rank": i,
                "input": [ai[name], bi[name], ci.get(name)],
                **evaluate(pred, old, bound, truth[i - 1]),
            }
        )
    data = tables(rows)
    seal(out, stamp, rows, first, data)
    print(render(data["second_scores.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
