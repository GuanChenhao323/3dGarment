"""Retrospective upper bound for selecting one of five fixed-plan drawings."""

import argparse
import sys
from pathlib import Path

from check_plan_evidence import check_design, render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import STRATA
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest


def counts(top, scores):
    # Take an OR of successes, never a conjunction across different drawings.
    heads = list(scores.values())

    def any_head(metric):
        return int(any(x[metric] for x in heads))

    incidence = top["incidence"]
    both = top["panels"] * top["stitches"]
    complete = any_head("complete")
    kind = any_head("full_kind")
    rule = any_head("full_rule")
    passed = any_head("verified")
    full = any_head("verified_rule")
    joint = any_head("joint")
    if not (
        joint <= full <= rule <= kind <= complete <= incidence <= both
        and full <= passed <= complete
    ):
        raise ValueError("Observed hierarchy changed")
    return {
        "n": 1,
        "wrong_stitch_count": 1 - top["stitches"],
        "other_count": top["stitches"] - both,
        "wrong_graph": both - incidence,
        "unmatched": incidence - complete,
        "no_kind": complete - kind,
        "no_value_or_side": kind - rule,
        "no_verification": rule - full,
        "no_self": full - joint,
        "any_complete": complete,
        "any_verified": passed,
        "any_rule": rule,
        "any_joint": joint,
        "any_exact_joint": any_head("exact_joint"),
        "all_verified": int(all(x["verified"] for x in heads)),
        "all_joint": int(all(x["joint"] for x in heads)),
        "free_complete": scores["free"]["complete"],
        "free_verified": scores["free"]["verified"],
        "free_joint": scores["free"]["joint"],
        "verified_without_rule": passed - full,
        "split_only": passed * rule - full,
    }


def run(root, first):
    private(root)
    m, f = inputs(root / "bounded_grade", "all", "grade_bounded_centers")
    _, t = inputs(root / "topology", "all", "grade_conditional_links")
    if m["sources"]["topology"] != digest(root / "topology/all/done.json"):
        raise ValueError("Topology changed")
    rows = []
    for i in PILOT if first else range(1, 501):
        g = checked(root / "bounded_grade", f, i)
        ref = checked(root / "topology", t, i)
        if (
            g["tags"] != ref["tags"]
            or g["input"]["topology"] != t[f"case_{i:03d}.json"]
        ):
            raise ValueError("Unpaired rows")
        s = g["scores"]
        top = ref["results"]["joint"]
        check_design(s)
        if set(s) != {
            "free",
            "graph",
            "shape",
            "bounded_graph",
            "bounded_shape",
        } or any(
            a[k] != top[k]
            for a in s.values()
            for k in ("incidence", "exact", "oriented")
        ):
            raise ValueError("Plan changed")
        rows.append((g["tags"], counts(top, s)))
    table = []
    for tag, n in STRATA.items():
        data = [d for tags, d in rows if tag in tags]
        if not first and n != len(data):
            raise ValueError("Wrong subgroup")
        if data:
            table.append(
                dict(support=tag, **{k: sum(r[k] for r in data) for k in data[0]})
            )
    return render(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    args = p.parse_args()
    raw = run(args.root, args.first)
    if args.published:
        if raw != Path("reports/curve_pool.csv").read_bytes():
            raise ValueError("Changed pool results")
        print("verified pooled development summary")
    else:
        sys.stdout.buffer.write(raw)
