"""Assess transfer from held-out training errors without reselecting proposals."""

import argparse
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_count_transitions as prior
from experiments.structure import predict_heldout_acceptance as pred
from experiments.structure.grade_transition_votes import GRADE

STUDY = "grade_heldout_acceptance"
ARMS = pred.scoring.POLICIES
METRICS = prior.METRICS


def assess(items, sig, models):
    decisions, archive, grades = items
    d = pred.pred.STUDY
    h = pred.base.STUDY
    if (
        decisions["input"][d] != sig[d]
        or grades["input"][d] != sig[d]
        or grades["input"][h] != decisions["input"][h]
        or archive["input"][h] != grades["input"][h]
    ):
        raise ValueError("Forecast mismatch")
    baseline = grades["height"]
    events = grades["events"]
    ids = [archive["choices"].index(a) for a in archive["order"]["whole"][:3]]
    valid = [j for j in ids if not events[j]["failure"]]
    if valid != [r["id"] for r in decisions["rows"]]:
        raise ValueError("Dropped option")
    gains = [j for j in valid if events[j]["incidence"] > baseline["incidence"]]
    loses = [j for j in valid if events[j]["incidence"] < baseline["incidence"]]
    if int(bool(gains)) != grades["results"]["whole"]["added"]:
        raise ValueError("Lost gain")
    scores = {"height": baseline}
    actions = {}
    for k in ARMS:
        choice = decisions["decisions"][k]
        if choice != pred.scoring.decision(decisions["rows"], k, models[k]):
            raise ValueError("Different decision")
        j = choice["chosen"]
        v = baseline if j < 0 else events[j]
        scores[k] = {m: v[m] for m in METRICS}
        actions[k] = j
    return {
        **{k: grades[k] for k in ("group", "unseen", "novel", "missing")},
        "scores": scores,
        "actions": actions,
        "gains": gains,
        "losses": loses,
        "compiled": len(valid),
        "attempts": len(ids),
        "empty": int(not valid),
        "infeasible": sum(events[j]["failure"] == "infeasible" for j in ids),
        "limit": sum(events[j]["failure"] == "limit" for j in ids),
    }


def tables(rows, training):
    scores = []
    pairs = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42), ("missing", 26)):
        sub = [r for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Wrong stratum")
        for k in ("height", *ARMS):
            ids = [v["actions"].get(k, -1) for v in sub]
            scores.append(
                {
                    "group": group,
                    "method": k,
                    "n": n,
                    "available": sum(bool(v["gains"]) for v in sub),
                    "empty": sum(v["empty"] for v in sub),
                    "changed": sum(j >= 0 for j in ids),
                    "different": sum(
                        j != v["actions"]["structural"]
                        for j, v in zip(ids, sub, strict=True)
                    ),
                    **{m: sum(v["scores"][k][m] for v in sub) for m in METRICS},
                }
            )
        for k, c in [(k, "height") for k in ARMS] + [
            ("commands", "structural"),
            ("commands", "shuffle"),
            ("structural", "shuffle"),
        ]:
            delta = np.array(
                [[v["scores"][k][m] - v["scores"][c][m] for m in METRICS] for v in sub],
                dtype=int,
            )
            stats = (
                cluster([r["group"] for r in sub], delta)
                if group == "all"
                else [{} for _ in METRICS]
            )
            for m, d, b in zip(METRICS, delta.T, stats, strict=True):
                pairs.append(
                    {
                        "group": group,
                        "method": k,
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
    t = {(r["group"], r["method"]): r for r in scores}
    gate = []
    for k in ("structural", "commands"):
        novel = t["novel", k]["incidence"]
        tests = {
            "novel": int(novel >= t["novel", "height"]["incidence"] + 2),
            "beats_shuffle": int(novel > t["novel", "shuffle"]["incidence"]),
            **{
                m: int(t["all", k][m] >= t["all", "height"][m])
                for m in ("incidence", "oriented", "named")
            },
        }
        gate.append(
            {
                "method": k,
                **tests,
                "advance": int(all(tests.values())),
                "command_gain": int(
                    k == "commands" and novel > t["novel", "structural"]["incidence"]
                ),
            }
        )
    train = {
        k: training.get(k, 0)
        for k in (
            "n",
            "valid",
            "overlap",
            "base",
            "available",
            "attempts",
            "compiled",
            "infeasible",
            "limit",
            "no_option",
            "gain",
            "loss",
            "tie",
        )
    }
    train["group"] = "training"
    dev = {
        "group": "development",
        "n": 500,
        "valid": t["all", "height"]["valid"],
        "overlap": "",
        "base": t["all", "height"]["incidence"],
        "available": t["all", "height"]["incidence"] + t["all", "height"]["available"],
        "attempts": sum(v["attempts"] for v in rows),
        "compiled": sum(v["compiled"] for v in rows),
        "no_option": sum(v["empty"] for v in rows),
        "gain": sum(len(v["gains"]) for v in rows),
        "loss": sum(len(v["losses"]) for v in rows),
    }
    dev["tie"] = dev["compiled"] - dev["gain"] - dev["loss"]
    dev["infeasible"] = sum(v["infeasible"] for v in rows)
    dev["limit"] = sum(v["limit"] for v in rows)
    return {
        "heldout_choice_" + k + ".csv": v
        for k, v in (
            ("scores", scores),
            ("pairs", pairs),
            ("gate", gate),
            ("training", [train, {k: dev[k] for k in train}]),
        )
    }


def run(root, receipt, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    training = read(root / pred.train.STUDY / "all/done.json")
    if not (
        cfg["training"] == digest(root / pred.train.STUDY / "all/done.json")
        and cfg["code"] == digest(Path(pred.__file__))
        and cfg["spec"] == digest(pred.train.SPEC)
        and cfg["archives"][pred.pred.STUDY] == pred.DRAW
    ):
        raise ValueError("Changed selector")
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "archives": {
            pred.STUDY: receipt,
            pred.pred.STUDY: pred.DRAW,
            prior.STUDY: GRADE,
        },
        "modules": [
            digest(Path(v.__file__))
            for v in (pred, pred.scoring, pred.pred.store, prior)
        ],
        "helpers": signature(("cluster_plan_rules",)),
    }

    def process(i, items, sig):
        return assess(items, sig, training["models"])

    if full:
        pred.pred.store.old.base.check(root / STUDY, "first")
    pred.pred.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        process,
        lambda rows: tables(rows, training["stats"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
