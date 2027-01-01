"""Measure voting losses and coverage on sealed proposal lists."""

import argparse
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_count_transitions as prior
from experiments.structure import transition_votes as pred

STUDY = "transition_votes_grade"
GRADE = "030d3d357445a40c4d2bbc2b92d84167a6a65a16cb526cb2a7db6a24b3ea2448"


def assess(items, sig):
    forecast, draw, record = items
    raw = pred.pred.STUDY
    if forecast["input"][raw] != sig[raw] or record["input"][raw] != sig[raw]:
        raise ValueError("Unpaired rows")
    height = record["height"]
    events = record["events"]
    scores = {}
    info = {}
    for k in pred.ARMS:
        arm = forecast["arms"][k]
        rows = arm["rows"]
        if [draw["choices"][r["id"]] for r in rows] != draw["order"][k][:3]:
            raise ValueError("Wrong menu")
        if any(r["valid"] != int(not events[r["id"]]["failure"]) for r in rows):
            raise ValueError("Wrong rejection")
        hits = [
            r
            for r in rows
            if r["valid"] and events[r["id"]]["incidence"] and not height["incidence"]
        ]
        if int(bool(hits)) != record["results"][k]["added"]:
            raise ValueError("Changed gains")
        info[k] = {
            "available": int(bool(hits)),
            "supported": int(any(r["support"] >= 3 for r in hits)),
            "endorsed": int(pred.choose(hits, "three") >= 0),
            "has_three": int(any(r["valid"] and r["support"] >= 3 for r in rows)),
        }
        scores[k] = {}
        for p in pred.POLICIES:
            j = arm["choices"][p]
            if j != pred.choose(rows, p):
                raise ValueError("Changed vote")
            v = height if j < 0 else events[j]
            scores[k][p] = {"changed": int(j >= 0), **{m: v[m] for m in prior.METRICS}}
    return {
        **{k: record[k] for k in ("group", "unseen", "novel", "missing", "height")},
        "scores": scores,
        "info": info,
    }


def tables(rows):
    scores = []
    pairs = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42), ("missing", 26)):
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Split drift")
        for k in pred.ARMS:
            info = {m: sum(r["info"][k][m] for r in sub) for m in rows[0]["info"][k]}
            for p in pred.POLICIES:
                current = [r["scores"][k][p] for r in sub]
                meta = {"group": g, "method": k, "policy": p}
                scores.append(
                    {
                        **meta,
                        "n": n,
                        **info,
                        **{m: sum(v[m] for v in current) for m in current[0]},
                    }
                )
                for c in ("height", "shift", "one") if p == "three" else ("height",):
                    control = [
                        r["height"] if c == "height" else r["scores"][k][c] for r in sub
                    ]
                    delta = np.array(
                        [
                            [v[m] - u[m] for m in prior.METRICS]
                            for v, u in zip(current, control, strict=True)
                        ],
                        dtype=int,
                    )
                    stats = (
                        cluster([r["group"] for r in sub], delta)
                        if g == "all"
                        else [{} for _ in prior.METRICS]
                    )
                    for m, d, b in zip(prior.METRICS, delta.T, stats, strict=True):
                        pairs.append(
                            {
                                **meta,
                                "control": c,
                                "metric": m,
                                "gain": int((d > 0).sum()),
                                "loss": int((d < 0).sum()),
                                **{
                                    s: b.get(s, "")
                                    for s in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                                },
                            }
                        )
    gate = []
    for k in pred.ARMS:

        def net(g, c, m, k=k):
            (v,) = [
                r
                for r in pairs
                if (r["group"], r["method"], r["policy"], r["control"], r["metric"])
                == (g, k, "three", c, m)
            ]
            return v["gain"] - v["loss"]

        z = {
            "novel": int(
                net("novel", "height", "incidence") >= 2
                and net("novel", "shift", "incidence") > 0
            ),
            **{
                m: int(net("all", "height", m) >= 0)
                for m in ("incidence", "oriented", "named")
            },
        }
        gate.append({"method": k, **z, "advance": int(all(z.values()))})
    return {
        "transition_vote_scores.csv": scores,
        "transition_vote_pairs.csv": pairs,
        "transition_vote_gate.csv": gate,
    }


def run(root, receipt, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    prev = read(root / prior.STUDY / "protocol.json")
    raw = pred.pred.STUDY
    if not (
        cfg["paired"] == prev["paired"]
        and cfg["archives"][raw] == prev["archives"][raw] == pred.DRAW
        and cfg["code"] == digest(Path(pred.__file__))
        and prev["code"] == digest(Path(prior.__file__))
        and cfg["spec"] == digest(pred.SPEC)
    ):
        raise ValueError("Changed inputs")
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "archives": {pred.STUDY: receipt, raw: pred.DRAW, prior.STUDY: GRADE},
        "modules": [digest(Path(v.__file__)) for v in (pred, pred.store, prior)],
        "helpers": signature(("cluster_plan_rules",)),
    }
    if full:
        pred.store.old.base.check(root / STUDY, "first")
    pred.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: assess(items, sig),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
