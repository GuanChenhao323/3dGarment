"""Score the sealed plans on both named seam items and unlabeled graph structure."""

import argparse
import json
from pathlib import Path

import numpy as np
from anonymous_pattern import END, NEXT, context, name, plan
from cluster_plan_rules import cluster
from header_coverage import PLANS
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import expected_seam_edits as pred
from experiments.structure import grade_height_routing as base

STUDY = "expected_seam_grade"
ARMS = pred.ARMS
METRICS = (
    "valid",
    "panels",
    "stitches",
    "both",
    "incidence",
    "oriented",
    "exact",
    "complete",
    "named",
    "address_edits",
    "role_edits",
    "signed_edits",
    "typed_edits",
    "pair_loss",
    "item_loss",
    "hits",
)


def measure(p, target, truth, baseline):
    z = base.grade(p, target, truth)
    sizes, links = target
    a = {(key, i) for key, n in sizes.items() for i in range(n)}
    b = {(tuple(sorted([x, y])), f) for x, y, f in links}
    c = set()
    for x, y, f in links:
        key = tuple(sorted((x, y)))
        kind, donor, _, _ = truth[key]
        c.add((key, f, kind, donor if kind != "seam_equal" else None))
    u = set()
    v = set()
    w = set()
    if z["valid"]:
        names, stitches, _ = plan(p["actions"])
        lookup = dict(zip(names, p["slots"], strict=True))
        for state, symbol in zip(context(p["actions"]), p["actions"], strict=True):
            if symbol not in (END, NEXT):
                u.add((lookup[name(state[0])], state[1]))
        for (x, y, f), op in zip(stitches, p["operations"], strict=True):
            ends = [(lookup[q], i) for q, i in (x, y)]
            key = tuple(sorted(ends))
            v.add((key, f))
            kind, donor = ("seam_equal", None) if op == 0 else (op[0], ends[op[1]])
            w.add((key, f, kind, donor))
        if (
            len(v) != len(w)
            or len(v) != z["pred"]
            or len(u) + len(names) != len(p["actions"])
        ):
            raise ValueError("Lost items")
    d = base.diagnostic(p, truth)["operations"]
    if not (len(w & c) <= d["side"] <= z["match"] and len(v & b) <= z["match"]):
        raise ValueError("Flip mismatch")
    return {
        **z,
        "changed": int(p.get("picks") != baseline.get("picks")),
        "side": d["side"],
        "address_edits": z["pred"] + z["target"] - 2 * z["match"],
        "role_edits": z["pred"] + z["target"] - 2 * d["side"],
        "boundary_edits": len(a ^ u),
        "signed_edits": len(b ^ v),
        "typed_edits": len(c ^ w),
        "pair_loss": len(a ^ u) + len(b ^ v),
        "item_loss": len(a ^ u) + len(c ^ w),
    }


def assess(p, old, hist, ref):
    target = base.old.structure(json.loads(ref["geometry_text"]))
    expected = base.expected(*base.reference(ref))
    plans = {"height": old, **p["plans"]}
    scores = {k: measure(plans[k], target, expected, old) for k in ARMS}
    if any(scores["height"][k] != v for k, v in hist["outputs"]["height"].items()):
        raise ValueError("Changed control")
    if any(
        scores["late"][k] != scores["edge"][k]
        for k in ("pair_loss", "oriented", "incidence", "exact")
    ):
        raise ValueError("Layout drift")
    return {
        **{k: hist[k] for k in ("unseen", "novel", "group")},
        "missing": int(hist["novel"] and not hist["outputs"]["union"]["stitches"]),
        "scores": scores,
        "layout": int(plans["late"].get("picks") != plans["joint"].get("picks")),
        "commands": int(
            plans["late"].get("operations") != plans["edge"].get("operations")
        ),
    }


def tables(rows):
    totals = []
    comparisons = []
    splits = []
    for g, n in zip(
        ("all", "unseen", "novel", "missing"), (500, 111, 42, 26), strict=True
    ):
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Population")
        for k in ARMS:
            totals.append(
                {
                    "group": g,
                    "method": k,
                    "n": n,
                    **{
                        m: sum(r["scores"][k][m] for r in seq)
                        for m in seq[0]["scores"][k]
                    },
                }
            )
        for a, b in (
            ("joint", "height"),
            ("joint", "late"),
            ("late", "edge"),
            ("edge", "height"),
        ):
            changes = np.array(
                [
                    [int(r["scores"][a][m]) - int(r["scores"][b][m]) for m in METRICS]
                    for r in seq
                ]
            )
            stats = (
                cluster([r["group"] for r in seq], changes)
                if g == "all"
                else [{} for _ in METRICS]
            )
            for k, v, t in zip(METRICS, changes.T, stats, strict=True):
                comparisons.append(
                    {
                        "group": g,
                        "arm": a,
                        "control": b,
                        "metric": k,
                        "higher": int((v > 0).sum()),
                        "lower": int((v < 0).sum()),
                        "sum": int(v.sum()),
                        **{
                            m: t.get(m, "")
                            for m in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
        for flag in (0, 1):
            sub = [s for s in seq if s["layout"] == flag]
            rec = {
                "group": g,
                "changed": flag,
                "n": len(sub),
                "late_changes": sum(s["commands"] for s in sub),
            }
            for m in ("both", "incidence", "oriented", "exact", "named", "item_loss"):
                delta = [s["scores"]["joint"][m] - s["scores"]["late"][m] for s in sub]
                rec[m + "_higher"] = sum(x > 0 for x in delta)
                rec[m + "_lower"] = sum(x < 0 for x in delta)
            splits.append(rec)
    t = {(r["group"], r["method"]): r for r in totals}
    z = t["novel", "joint"]["incidence"]
    gate = {
        "novel": int(z >= 2 + t["novel", "height"]["incidence"]),
        "edge": int(z > t["novel", "edge"]["incidence"]),
        "order": int(
            t["all", "joint"]["oriented"] >= t["all", "height"]["oriented"] - 5
        ),
        "program": int(t["all", "joint"]["named"] >= t["all", "late"]["named"]),
    }
    gate["advance"] = int(all(gate.values()))
    return {
        "seam_edits_" + k + ".csv": v
        for k, v in (
            ("scores", totals),
            ("pairs", comparisons),
            ("split", splits),
            ("gate", [gate]),
        )
    }


def run(root, paired, refs, receipt, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    if not (
        cfg["spec"] == digest(pred.SPEC)
        and cfg["code"] == digest(Path(pred.__file__))
        and cfg["paired"]
        == digest(paired / "paired.json")
        == read(root / "degree_selection_grade/protocol.json")["paired"]
    ):
        raise ValueError("Different plans")
    cohort = base.old.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "archives": {
            pred.STUDY: receipt,
            pred.base.STUDY: pred.prev.CONTROL,
            "degree_selection_grade": PLANS,
        },
        "paired": cfg["paired"],
        "refs": digest(refs),
        "modules": [digest(Path(m.__file__)) for m in (base, pred, pred.store)],
        "helpers": signature(
            (
                "cluster_plan_rules",
                "grade_typed_links",
                "grade_conditional_links",
                "stitch_topology",
                "score_coupled_images",
                "header_coverage",
            )
        ),
    }

    def process(i, items, sig):
        p, h, a = items
        if p["input"][pred.base.STUDY] != sig[pred.base.STUDY]:
            raise ValueError("Unpaired inputs")
        return assess(p, h["plans"]["height"], a, cohort[i - 1])

    if full:
        pred.store.old.base.check(root / STUDY, "first")
    pred.store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    cli.add_argument("receipt")
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
