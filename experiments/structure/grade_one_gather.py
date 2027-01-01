"""Simulate one named ratio response and audit collateral changes on a frozen layout."""

import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_bundle_success as previous
from experiments.structure import one_gather as ask

ordered = previous.ordered
STUDY = "one_gather_grade"
CONTROL = "238b72a1d43816808fc741015442d844141732486efb00e00b05b49891c3c152"
ARMS = ("height", "single", "tied", "all", "constant")
METRICS = ("named", "signed", "exact", "other_hits")


def respond(q, seams, ops, truth):
    i = q["query"]
    if i is None:
        return None
    a, b, _ = seams[i]
    _, side, _ = ops[i]
    target = truth.get(ordered.pair(a, b))
    if target is None or target[0] != "gather" or tuple(target[1]) != (a, b)[side]:
        return None
    return float(
        Decimal(str(target[2])).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    )


def apply(q, ops, value, arm):
    if arm not in ARMS:
        raise ValueError("Unknown intervention")
    result = ops.copy()
    if value is None or arm == "height":
        return result
    selected = {
        "single": [q["query"]],
        "tied": q["tied"],
        "constant": q["tied"],
        "all": q["all"],
    }[arm]
    if q["query"] not in selected or not set(q["tied"]) <= set(q["all"]):
        raise ValueError("Bad recipient set")
    for i in selected:
        kind, side, _ = ops[i]
        if kind != "gather":
            raise ValueError("Wrong instruction")
        result[i] = [kind, side, 1.5 if arm == "constant" else value]
    return result


def passes(seams, ops, truth):
    hits = set()
    for i, ((a, b, _), op) in enumerate(zip(seams, ops, strict=True)):
        t = truth.get(ordered.pair(a, b))
        if t is None:
            continue
        if not op:
            ok = t[0] == "seam_equal"
        else:
            k, d, v = op
            ok = ordered.agreement(
                t[0], t[2], t[3], (k, (a, b)[d], (a, b)[1 - d], v), tuple(t[1])
            ).get("three", 0)
        if ok:
            hits.add(i)
    return hits


def assess(items, sig, ref):
    q, h, g = items
    if any(
        x["input"][ask.HEIGHT] != sig[ask.HEIGHT]
        or x["input"][ask.pred.STUDY] != g["input"][ask.pred.STUDY]
        for x in (q, g)
    ):
        raise ValueError("Changed question source")
    p = h["plans"]["height"]
    _, seams = ordered.named(p)
    ops = p["operations"]
    gt = ordered.structure(json.loads(ref["geometry_text"]))
    truth = ordered.expected(*ordered.reference(ref))
    ann = ordered.annotated(gt, truth=truth)
    target = tuple(ordered.rings(ann, m) for m in (True, False))
    answer = respond(q, seams, ops, truth)
    scores = {}
    before = passes(seams, ops, truth)
    asked = {q["query"]}
    for arm in ARMS:
        choices = apply(q, ops, answer, arm)
        r = previous.mark(p, choices, gt, truth, target)
        hits = passes(seams, choices, truth)
        if (
            r["hits"] != len(hits)
            or r["role_edits"]
            or (arm == "height" and any(v != g["scores"][arm][k] for k, v in r.items()))
        ):
            raise ValueError("Named seam or role mismatch")
        r.update(
            other_hits=len(hits - asked),
            other_gain=len(hits - before - asked),
            other_loss=len(before - hits - asked),
            asked_hit=len(hits & asked),
            answered_fail=int(answer is not None and not r["named"]),
        )
        scores[arm] = r
    return {
        **{k: g[k] for k in ("group", "unseen", "novel", "missing")},
        "requested": int(q["query"] is not None),
        "answered": int(answer is not None),
        "many": int(len(q["tied"]) > 1),
        "sent_many": int(answer is not None and len(q["tied"]) > 1),
        "value": answer,
        "scores": scores,
    }


def decide(r):
    a, h, b = r["tied"], r["height"], r["all"]
    return {
        "advance": int(
            a["named"] >= h["named"] + 5
            and all(a["named"] > r[k]["named"] for k in ("constant", "single"))
            and all(a[m] >= h[m] for m in ("signed", "exact"))
        ),
        "prefer_all": int(all(b[m] >= a[m] for m in ("named", "other_hits"))),
    }


def tables(rows):
    scores = []
    pairs = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42), ("missing", 26)):
        sub = [r for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Wrong cohort")
        for k in ARMS:
            v = [r["scores"][k] for r in sub]
            scores.append(
                {
                    "group": group,
                    "method": k,
                    "designs": n,
                    **{
                        f: sum(r[f] for r in sub)
                        for f in ("requested", "answered", "many", "sent_many")
                    },
                    **{f: sum(r[f] for r in v) for f in v[0]},
                }
            )
        for k, c in [
            *((k, "height") for k in ARMS[1:]),
            ("tied", "single"),
            ("tied", "constant"),
            ("tied", "all"),
        ]:
            d = np.array(
                [[r["scores"][k][m] - r["scores"][c][m] for m in METRICS] for r in sub]
            )
            stats = (
                cluster([r["group"] for r in sub], d)
                if group == "all"
                else [{} for _ in METRICS]
            )
            for m, x, b in zip(METRICS, d.T, stats, strict=True):
                pairs.append(
                    {
                        "group": group,
                        "method": k,
                        "control": c,
                        "metric": m,
                        "gained_designs": int((x > 0).sum()),
                        "lost_designs": int((x < 0).sum()),
                        **{
                            f: b.get(f, "")
                            for f in (
                                "groups",
                                "delta_ppm",
                                "lo_ppm",
                                "hi_ppm",
                                "max_gain",
                                "leave_min",
                            )
                        },
                    }
                )
    gate = decide({r["method"]: r for r in scores if r["group"] == "all"})
    return {
        "one_gather_scores.csv": scores,
        "one_gather_pairs.csv": pairs,
        "one_gather_gate.csv": [gate],
    }


def run(root, paired, refs, receipt, full, published):
    cfg = read(root / ask.STUDY / "protocol.json")
    prior = read(root / previous.STUDY / "protocol.json")
    if not (
        cfg["spec"] == digest(ask.SPEC)
        and cfg["code"] == digest(Path(ask.__file__))
        and prior["code"] == digest(Path(previous.__file__))
        and cfg["paired"] == prior["paired"] == digest(paired / "paired.json")
        and prior["refs"] == digest(refs)
    ):
        raise ValueError("Changed sources")
    cohort = ordered.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "paired": cfg["paired"],
        "refs": prior["refs"],
        "archives": {
            ask.STUDY: receipt,
            ask.HEIGHT: ask.pred.vocabulary.pred.pred.CONTROL,
            previous.STUDY: CONTROL,
        },
        "modules": [
            digest(Path(v.__file__))
            for v in (ask, ask.pred.store, previous, previous.base.prior.base)
        ],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "cluster_plan_rules",
                "score_coupled_images",
                "score_rule_recovery",
                "score_stitch_program",
            )
        ),
    }
    if full:
        ask.pred.store.old.base.check(root / STUDY, "first")
    ask.pred.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: assess(items, sig, cohort[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
