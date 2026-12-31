"""Grade size forecasts separately from legal plans after intervention or fallback."""

import argparse
import json
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from header_coverage import PLANS
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import band_degree_totals as pred
from experiments.structure import grade_height_routing as base

STUDY = "grade_band_degree_totals"
SOURCES = {
    pred.STUDY: "0219b83b4dde1fc040a1a0371938fca63a245429f5b2fbcf902fa0e3c5d250e9",
    pred.base.STUDY: pred.CONTROL,
    "degree_selection_grade": PLANS,
}
ARMS = ("height", *pred.ARMS)
MEASURES = (
    "valid",
    "panels",
    "stitches",
    "both",
    "incidence",
    "oriented",
    "exact",
    "complete",
    "named",
    "hits",
)
PAIR = ("proposal", "top4", "both", "incidence", "oriented", "exact", "named")


def resolve(p, original, name):
    if name == "height":
        return original, ""
    q = p["proposals"][name]
    if "reuse" in q:
        owner = q["reuse"]
        if ARMS.index(owner) >= ARMS.index(name):
            raise ValueError("Reuse cycle")
        return resolve(p, original, owner)
    if "failure" in q:
        if q["failure"] not in ("exhausted", "node_limit"):
            raise ValueError("Solver status")
        return original, q["failure"]
    return q["plan"], ""


def assess(p, old, hist, ref):
    obj = json.loads(ref["geometry_text"])
    target = base.old.structure(obj)
    expected = base.expected(*base.reference(ref))
    pair = [len(obj["panels"]), len(obj["stitches"])]
    if p["initial"] != pred.counts(old):
        raise ValueError("Changed base")
    out = {}
    for k in ARMS:
        plan, err = resolve(p, old, k)
        menu = [p["initial"]] if k == "height" else p["orders"][k]
        if not 1 <= len(menu) <= 4 or len({tuple(i) for i in menu}) != len(menu):
            raise ValueError("Wrong shortlist")
        if pred.counts(plan) != (p["initial"] if err else menu[0]):
            raise ValueError("Different proposal")
        r = base.grade(plan, target, expected)
        if k == "height" and r != hist["outputs"][k]:
            raise ValueError("Baseline drift")
        if r["both"] != int(pair == pred.counts(plan)):
            raise ValueError("Count drift")
        out[k] = {
            "proposal": int(pair == menu[0]),
            "top4": int(pair in menu),
            "top4_stitches": int(any(t == pair[1] for _, t in menu)),
            "infeasible": int(err == "exhausted"),
            "limit": int(err == "node_limit"),
            "changed": int(plan["picks"] != old["picks"]),
            **{m: r[m] for m in MEASURES},
        }
    return {
        **{k: hist[k] for k in ("unseen", "novel", "group")},
        "missing": int(hist["novel"] and not hist["outputs"]["union"]["stitches"]),
        "scores": out,
    }


def tables(rows):
    scores = []
    pairs = []
    arrays = []
    groups = {
        k: [r for r in rows if k == "all" or r[k]]
        for k in ("all", "unseen", "novel", "missing")
    }
    if list(map(len, groups.values())) != [500, 111, 42, 26]:
        raise ValueError("Population")
    for group, sub in groups.items():
        for k in ARMS:
            scores.append(
                {
                    "group": group,
                    "method": k,
                    "n": len(sub),
                    **{
                        m: sum(r["scores"][k][m] for r in sub)
                        for m in rows[0]["scores"][k]
                    },
                }
            )
        for k in ("height", "intact", "permuted"):
            for m in PAIR:
                if k == "height" and m == "top4":
                    continue
                d = np.array(
                    [int(r["scores"]["split"][m]) - int(r["scores"][k][m]) for r in sub]
                )
                pairs.append(
                    {
                        "group": group,
                        "control": k,
                        "metric": m,
                        "gain": int(sum(d > 0)),
                        "loss": int(sum(d < 0)),
                    }
                )
                if group == "all":
                    arrays.append(d)
    records = [r for r in pairs if r["group"] == "all"]
    intervals = []
    for r, u in zip(
        records,
        cluster([r["group"] for r in rows], np.column_stack(arrays)),
        strict=True,
    ):
        if u["groups"] != 325:
            raise ValueError("Changed groups")
        intervals.append(
            {**r, **{k: u[k] for k in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")}}
        )
    t = {(r["group"], r["method"]): r for r in scores}
    hits = t["novel", "split"]["incidence"]
    promote = (
        hits >= t["novel", "height"]["incidence"] + 2
        and hits > max(t["novel", k]["incidence"] for k in ("intact", "permuted"))
        and t["all", "split"]["oriented"] >= t["all", "height"]["oriented"] - 5
    )
    gate = {
        "draw": int(promote),
        "expand": int(not promote and t["missing", "split"]["top4"] >= 4),
    }
    return {
        "band_totals_scores.csv": scores,
        "band_totals_pairs.csv": pairs,
        "band_totals_intervals.csv": intervals,
        "band_totals_gate.csv": [gate],
    }


def run(root, paired, refs, full, published):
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
        "archives": SOURCES,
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
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
