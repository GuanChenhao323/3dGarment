"""Check one image-selected structure against the previously sealed support bounds."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, rings
from audit_seam_menus import SEALED
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_seam_probability import evaluate
from grade_typed_links import METRICS, SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_borrow_options import ARMS, SPEC
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

PRED = "83e995d58abf7a04c02347052b918d2316acbea031a5675c6a5b1f711e61e971"
CEILING = "ad65f6fe0861f3cdb3cd56e847328b49156b31799717be7b71ce4650478eb839"
TEST = ("incidence", "oriented", "exact", "kind", "donor", "full")


def possible(info, mode):
    if info["distance"] <= 0:
        return info["distance"] == 0
    if mode in ("joint", "closed"):
        return False
    z = info["sources"]["shift" if mode == "shift" else "nearest"]
    return bool(z and (mode == "many" or z["n"] == 1))


def grade(row, base, info, ref):
    target = structure(json.loads(ref["geometry_text"]))
    ring = rings(annotated(target, truth=expected(*reference(ref))), True)
    result = {}
    for m in ARMS:
        v = row["plans"][m]
        if "failure" in v:
            z = dict.fromkeys((*METRICS, "kind", "donor", "full"), 0)
        else:
            t = tally(v, target, None)
            view = {
                **v,
                "budgets": {k: h for k, h in v["budgets"].items() if any(h["mask"])},
            }
            z = evaluate(view, {k: t[k] for k in METRICS}, target, ring)
        if m == "joint" and z != base["scores"]["joint"]:
            raise ValueError("Original selector drift")
        if z["oriented"] and not possible(info, m):
            raise ValueError("Prediction exceeds support")
        extra = v.get("extra", [])
        result[m] = {
            **z,
            "changed": int(
                "picks" in v and v["picks"] != row["plans"]["joint"]["picks"]
            ),
            "failed": int("failure" in v),
            "borrow": int(bool(extra)),
            "outside": len(extra),
            "multiple": int(bool(extra) and not v["common_sources"]),
            "available": int(possible(info, m)),
            "recovered": int(info["distance"] > 0 and z["oriented"]),
        }
    return result


def summarize(rows):
    counts = []
    pairs = []
    effects = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if len(g) != n:
            raise ValueError("Cohort changed")
        for m in ARMS:
            xs = [r["scores"][m] for r in g]
            counts.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    **{k: sum(x[k] for x in xs) for k in xs[0]},
                }
            )
            # Separate the eligible single-source targets from the other missing structures.
            for group in ("reachable", "remaining"):
                cases = [
                    r["scores"][m]
                    for r in g
                    if r["missing"]
                    and bool(r["scores"]["one"]["available"]) == (group == "reachable")
                ]
                effects.append(
                    {
                        "support": tag,
                        "group": group,
                        "method": m,
                        "n": len(cases),
                        **{
                            k: sum(x[k] for x in cases)
                            for k in (
                                "borrow",
                                "failed",
                                "both",
                                "incidence",
                                "oriented",
                                "kind",
                                "donor",
                                "full",
                            )
                        },
                    }
                )
        spec = [(m, k) for m in ARMS if m != "one" for k in TEST]
        delta = np.array(
            [[r["scores"]["one"][k] - r["scores"][m][k] for m, k in spec] for r in g]
        )
        pooled = cluster([r["group"] for r in g], delta)
        for (m, k), col, (avg, lo, hi), t in zip(
            spec, delta.T, interval(delta), pooled, strict=True
        ):
            if avg != t["delta_ppm"]:
                raise ValueError("Interval drift")
            pairs.append(
                {
                    "support": tag,
                    "control": m,
                    "metric": k,
                    "n": n,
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
    data = {(r["support"], r["method"]): r for r in counts}

    def diff(tag="novel", m="joint", k="oriented"):
        return data[tag, "one"][k] - data[tag, m][k]

    hits = data["novel", "one"]["recovered"]
    if (
        data["novel", "one"]["available"] != 19
        or data["novel", "many"]["available"] != 30
    ):
        raise ValueError("Wrong source bound")
    ok = (
        diff() >= 3
        and all(diff(m=m) > 0 for m in ("closed", "shift", "many"))
        and hits > 0
        and diff("all") >= 0
        and diff("unseen") >= 0
        and diff("all", k="full") >= 0
    )
    return {
        "borrow_counts.csv": counts,
        "borrow_pairs.csv": pairs,
        "borrow_missing.csv": effects,
        "borrow_gate.csv": [{"advance": int(ok), "recovered": hits}],
    }


def run(root, paired, refs, first, published):
    private(root)
    p = root / "borrow_options"
    q = root / "seam_mass_grade"
    d = root / "option_sources"
    a, af = inputs(p, "all", "predict_borrow_options")
    b, bf = inputs(q, "all", "grade_seam_probability")
    c, cf = inputs(d, "all", "audit_option_sources")
    if not (
        digest(p / "all/done.json") == PRED
        and digest(q / "all/done.json") == SEALED
        and digest(d / "all/done.json") == CEILING
        and digest(paired / "paired.json") == b["paired"] == a["paired"]
        and digest(refs) == b["refs"] == c["refs"]
        and a["spec"] == digest(SPEC)
    ):
        raise ValueError("Source drift")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "pred": PRED,
        "grade": SEALED,
        "sources": CEILING,
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **c["helpers"],
            **signature(
                (
                    "grade_seam_probability",
                    "audit_option_sources",
                    "predict_borrow_options",
                    "grade_conditional_links",
                )
            ),
        },
    }
    out = root / "borrow_options_grade"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Score inputs drift")
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        old = checked(q, bf, i)
        bound = checked(d, cf, i)
        pred = checked(p, af, i)
        key = f"case_{i:03d}.json"
        if (
            pred["input"][0] != old["input"][0]
            or pred["input"][1:] != bound["input"][1:]
            or any(old[k] != bound[k] for k in ("novel", "unseen"))
        ):
            raise ValueError("Design mismatch")
        scores = grade(pred, old, bound, truth[i - 1])
        row = {
            "rank": i,
            "input": [af[key], bf[key], cf[key]],
            "scores": scores,
            "missing": int(bound["distance"] > 0),
            **{k: old[k] for k in ("group", "unseen", "novel")},
        }
        row = json.loads(json.dumps(row))
        if published and checked(out, idx, i) != {
            **row,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Score drift")
        rows.append(row)
    t = {} if first else summarize(rows)
    if published:
        for k, v in t.items():
            if (
                not render(v)
                == (Path("reports") / k).read_bytes()
                == (out / "all" / k).read_bytes()
            ):
                raise ValueError("Aggregate drift")
        print("Verified all six blind choices, source bounds and ordered instructions")
        return
    seal(out, meta, rows, first, t)
    for k in t:
        print(k, digest(out / "all" / k))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
