"""Evaluate complete group omissions, partial errors and external coverage."""

import argparse
import json
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from header_coverage import PLANS
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_height_routing as base
from experiments.structure import repeated_presence as pred

STUDY = "repeated_presence_grade"
ARMS = ("height", *pred.ARMS)
METRICS = (
    "roster",
    "missing_panels",
    "extras",
    "co_absent",
    "both",
    "incidence",
    "oriented",
    "exact",
    "named",
    "hits",
)


def splits(groups, bits):
    return sum(0 < sum(bits[j] for j in g) < len(g) for g in groups)


def classify(groups, keys, truth, pick, odds):
    # The grouping contains mixed panel, external contact and self-contact slots.
    names = {key[0] for key in keys if len(key) == 1}
    given = {key[0] for key in truth if len(key) == 1}
    actual = {k[0] for k, x in zip(keys, pick, strict=True) if len(k) == 1 and x}
    ref = [k in truth for k in keys]
    partial = single = co = pos = blocks = positive = only_panel = 0
    events = []
    for i, g in enumerate(groups):
        members = [j for j in g if len(keys[j]) == 1 and ref[j]]
        miss = sum(not pick[j] for j in members)
        if not miss:
            continue
        if len(members) == 1:
            single += 1
        elif miss == len(members):
            co += miss
            net = int(sum(odds[j] for j in g) > 0)
            pos += net * miss
            positive += net
            blocks += 1
            only_panel += int(sum(odds[j] for j in members) > 0)
            events.append([i, len(members), net])
        else:
            partial += miss
    n = len(given - actual)
    if n != single + partial + co + len(given - names):
        raise ValueError("Panel count mismatch")
    return {
        "reference_panel": len(given),
        "absent_slots": len(given - names),
        "pred_panel": len(actual),
        "missing_panels": n,
        "extras": len(actual - given),
        "roster": int(actual == given),
        "single": single,
        "partial": partial,
        "co_absent": co,
        "positive_panels": pos,
        "blocks": blocks,
        "positive": positive,
        "panel_vote": only_panel,
        "ref_split": int(splits(groups, ref) > 0),
        "split": int(splits(groups, pick) > 0),
    }, events


def assess(p, old, hist, ref, cfg):
    obj = json.loads(ref["geometry_text"])
    target = base.old.structure(obj)
    truth = {(a,) for a in target[0]}
    truth.update(tuple(sorted((a[0], b[0]))) for a, b, _ in target[1])
    keys = list(map(tuple, cfg["keys"]))
    expected = base.expected(*base.reference(ref))
    scores = {}
    events = {}
    for k, v in {"height": old, **p["plans"]}.items():
        r = base.grade(v, target, expected)
        if k == "height" and r != hist["outputs"][k]:
            raise ValueError("Archived scores changed")
        bits = [int(bool(x)) for x in v.get("picks", [0] * len(keys))]
        info, events[k] = classify(cfg["groups"], keys, truth, bits, p["odds"])
        if info["pred_panel"] != len(v.get("slots", [])):
            raise ValueError("Wrong presence")
        scores[k] = {**r, **info, "changed": int(v.get("picks") != old["picks"])}
    return {
        **{k: hist[k] for k in ("unseen", "novel", "group")},
        "missing": int(hist["novel"] and not hist["outputs"]["union"]["stitches"]),
        "scores": scores,
        "events": events,
    }


def tables(rows):
    scores = []
    contrasts = []
    blocks = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42), ("missing", 26)):
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Population")
        for k in ARMS:
            z = [r["scores"][k] for r in sub]
            scores.append(
                {
                    "group": g,
                    "method": k,
                    "n": n,
                    **{m: sum(s[m] for s in z) for m in z[0]},
                }
            )
            for a, b in [(2, 2), (3, 4), (5, 100)]:
                events = [ep for r in sub for ep in r["events"][k] if a <= ep[1] <= b]
                blocks.append(
                    {
                        "group": g,
                        "method": k,
                        "size_min": a,
                        "events": len(events),
                        "panels": sum(t[1] for t in events),
                        "positive": sum(t[2] for t in events),
                    }
                )
        for k in ("height", "presence", "permuted"):
            d = np.array(
                [
                    [
                        int(r["scores"]["whole"][m]) - int(r["scores"][k][m])
                        for m in METRICS
                    ]
                    for r in sub
                ]
            )
            stats = (
                cluster([r["group"] for r in sub], d)
                if g == "all"
                else [{} for _ in METRICS]
            )
            for m, v, c in zip(METRICS, d.T, stats, strict=True):
                contrasts.append(
                    {
                        "group": g,
                        "control": k,
                        "metric": m,
                        "higher": int((v > 0).sum()),
                        "lower": int((v < 0).sum()),
                        "sum": int(v.sum()),
                        **{
                            t: c.get(t, "")
                            for t in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    t = {(r["group"], r["method"]): r for r in scores}
    q = t["novel", "whole"]["incidence"]
    gate = {
        "novel": int(
            q >= t["novel", "height"]["incidence"] + 2
            and q > t["novel", "permuted"]["incidence"]
        )
    }
    for m in ("oriented", "named"):
        gate[m] = int(t["all", "whole"][m] >= t["all", "height"][m])
    gate["advance"] = int(all(gate.values()))
    return {
        "repeated_presence_" + k + ".csv": v
        for k, v in (
            ("scores", scores),
            ("pairs", contrasts),
            ("blocks", blocks),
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
            pred.base.STUDY: pred.CONTROL,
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
        return assess(p, h["plans"]["height"], a, cohort[i - 1], cfg)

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
