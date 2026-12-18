"""Replay crossed plans, partition paired verdict changes and test the frozen screen."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_crossing_support import reference
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from exchange_panel_scores import MIX, PRIOR, SPEC, crossed, verify
from factor_crossings import menu
from grade_panel_hierarchy import SUBSETS, score
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from seam_fragments import signature

GRADE = "c09b1613e299235b3b04d3c7eae9c385a76c620836c18cdf357628b5bd01e6b7"
FIELDS = (
    "valid",
    "both",
    "incidence",
    "oriented",
    "exact",
    "presence",
    "degree",
    "counts",
    "mask",
)
METHODS = ("flat", "degree", "random", *MIX)


def attribute(v):
    a = v["flat"]["incidence"]
    b = v["degree"]["incidence"]
    if a == b:
        return "stable", "stable"
    left = v["degree_panels"]["incidence"] == b
    right = v["degree_links"]["incidence"] == b
    return ("gain" if b else "loss"), ("neither", "panels", "links", "both")[
        int(left) + 2 * int(right)
    ]


def tables(rows):
    scores = []
    pairs = []
    switches = []
    gate = []
    for tag, n in SUBSETS.items():
        seq = [r for r in rows if tag in r["tags"]]
        if len(seq) != n:
            raise ValueError("Changed support")
        for k in METHODS:
            scores.append(
                {
                    "support": tag,
                    "method": k,
                    "n": n,
                    **{t: sum(r["scores"][k][t] for r in seq) for t in FIELDS},
                }
            )
        for direction in ("gain", "loss"):
            changed = [r for r in seq if r["change"] == direction]
            switches.append(
                {
                    "support": tag,
                    "change": direction,
                    "n": len(changed),
                    **{
                        t: sum(r["flip"] == t for r in changed)
                        for t in ("neither", "panels", "links", "both")
                    },
                }
            )
        keys = [
            ("degree_" + s, c)
            for s in ("panels", "links")
            for c in ("flat", "degree", "random_" + s)
        ]
        x = np.array(
            [
                [
                    r["scores"][m]["incidence"] - r["scores"][c]["incidence"]
                    for m, c in keys
                ]
                for r in seq
            ]
        )
        for (m, c), v, g in zip(
            keys, x.T, cluster([r["group"] for r in seq], x), strict=True
        ):
            if tag == "all" and g["groups"] != 325:
                raise ValueError("Wrong contour groups")
            pairs.append(
                {
                    "support": tag,
                    "method": m,
                    "control": c,
                    "gain": int((v > 0).sum()),
                    "loss": int((v < 0).sum()),
                    **g,
                }
            )

    def get(t, k, f):
        return next(s[f] for s in scores if s["method"] == k and s["support"] == t)

    gains = [r for r in rows if r["change"] == "gain" and "novel" in r["tags"]]
    if len(gains) != 3:
        raise ValueError("Original gains changed")
    for side in ("panels", "links"):
        m = "degree_" + side
        retained = sum(r["scores"][m]["incidence"] for r in gains)
        lead = get("novel", m, "incidence") - get(
            "novel", "random_" + side, "incidence"
        )
        diff = {
            f: get("all", m, f) - get("all", "flat", f)
            for f in ("incidence", "oriented", "exact")
        }
        gate.append(
            {
                "method": m,
                "retained": retained,
                "novel_lead": lead,
                **diff,
                "single_head": int(
                    retained == 3 and lead >= 3 and min(diff.values()) >= 0
                ),
            }
        )
    return {
        "panel_exchange_scores.csv": scores,
        "panel_exchange_pairs.csv": pairs,
        "panel_exchange_flips.csv": switches,
        "panel_exchange_decision.csv": gate,
    }


def run(root, paired, refs, first, published):
    private(root)
    src = root / "hierarchy_exchange"
    pred = root / "hierarchy_plans"
    grade = root / "hierarchy_grade"
    a, idx = inputs(src, "all", "exchange_panel_scores")
    b, ff = inputs(pred, "all", "plan_panel_hierarchy")
    c, gg = inputs(grade, "all", "grade_panel_hierarchy")
    if not (
        a["pred"] == c["pred"] == digest(pred / "all/done.json") == PRIOR
        and digest(grade / "all/done.json") == GRADE
        and b["paired"] == digest(paired / "paired.json")
        and c["refs"] == digest(refs)
        and a["spec"] == digest(SPEC)
    ):
        raise ValueError("Unpaired inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **c["helpers"],
            **a["helpers"],
            **signature(("exchange_panel_scores", "grade_panel_hierarchy")),
        },
        "pred": digest(src / "all/done.json"),
        "prior": GRADE,
        "spec": a["spec"],
    }
    dst = root / "hierarchy_exchange_grade"
    if published:
        old, files = inputs(dst, "all", Path(__file__).stem)
        if old != stamp:
            raise ValueError("Changed run")
    d, _, _ = menu(root)
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        row = checked(src, idx, i)
        raw = checked(pred, ff, i)
        prev = checked(grade, gg, i)
        if not row["input"] == prev["input"][0] == ff[name]:
            raise ValueError("Wrong input")
        target, v, _ = reference(json.loads(truth[i - 1]["geometry_text"]))
        scores = {k: prev["scores"][k] for k in METHODS if k not in MIX}
        for k in MIX:
            z = crossed(d, raw["logits"], k)
            p = row["plans"][k]
            verify(d, z, p)
            scores[k] = score(d, z, p, target, v)
        change, flip = attribute(scores)
        r = {
            "rank": i,
            "input": [idx[name], gg[name]],
            "scores": scores,
            "tags": prev["tags"],
            "group": prev["group"],
            "change": change,
            "flip": flip,
        }
        if published and checked(dst, files, i) != {
            **r,
            "source": digest(dst / "protocol.json"),
        }:
            raise ValueError("Grade changed")
        rows.append(r)
    data = {} if first else tables(rows)
    if published:
        for k, t in data.items():
            if (
                not render(t)
                == (Path("reports") / k).read_bytes()
                == (dst / "all" / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Verified exchanged score families and paired verdicts")
        return
    seal(dst, stamp, rows, first, data)
    for k in data:
        print(k, digest(dst / "all" / k))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
