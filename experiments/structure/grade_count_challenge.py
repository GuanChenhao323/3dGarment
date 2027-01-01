"""Measure the consequences and score decomposition of local stitch-count challenges."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import count_challenge as pred
from experiments.structure import grade_cover_count_marginals as previous
from experiments.structure.explain_forced_panel_groups import named

STUDY = "count_challenge_grade"
GRADE = "52f3186c4a20b936593228c69e53e373ed3f5d91956a096a2b17e8a49050d6bd"
base = previous.base
ARMS = ("height", *pred.ARMS)
METRICS = (
    "valid",
    "stitches",
    "incidence",
    "oriented",
    "exact",
    "named",
    "exact_named",
)
TERMS = (
    "focal",
    "other",
    "own",
    "rest",
    "mask",
    "fine",
    "net",
    "global",
    "local",
    "shift",
)
PARTS = ("retained", "extra", "missing")


def label(key, required, truth, old, c):
    if old[key] == c:
        raise ValueError("No count change")
    if not set(key) <= required:
        return "extra"
    return "fix" if truth[key] == c else "break" if old[key] == truth[key] else "swap"


def classify(target, required, active, old, new, key=None):
    e = previous.errors(required, active, target, old, new, {}, None)
    out = {k: e[k]["wrong"] for k in PARTS}
    out["wrong"] = sum(out.values())
    for k in ("retained", "extra"):
        for action in ("fixed", "broken"):
            value = e[k][action]
            out[k + "_" + action] = value
            if key is not None and (set(key) <= required) == (k == "retained"):
                value -= int(
                    (action == "fixed" and new[key] == target[key])
                    or (action == "broken" and old[key] == target[key])
                )
            out[k + "_other_" + action] = value
            if value < 0:
                raise ValueError("Misclassified focal error")
    return out


def assess(items, sig, ref, keys):
    d, h, prior = items
    raw = pred.pred.base.STUDY
    if (
        d["input"][raw] != sig[raw]
        or prior["input"][raw] != sig[raw]
        or d["selected"] != pred.choose(d["rows"])
    ):
        raise ValueError("Unpaired plans")
    old = h["plans"]["height"]
    target = base.old.structure(json.loads(ref["geometry_text"]))
    expected = base.expected(*base.reference(ref))
    truth = Counter(tuple(sorted((a[0], b[0]))) for a, b, _ in target[1])
    required = set(target[0])
    active = set(old["slots"])
    before = named(old)

    def mark(v, k=None):
        r = base.grade(v, target, expected)
        if r["valid"] and set(v["slots"]) != active:
            raise ValueError("Changed roster")
        score = {
            **{m: r[m] for m in METRICS[:-1]},
            "exact_named": r["exact"] * r["named"],
        }
        return score, classify(truth, required, active, before, named(v), k) if r[
            "valid"
        ] else None

    same, original = mark(old)
    if same != {m: prior["scores"]["height"][m] for m in METRICS}:
        raise ValueError("Height changed")
    events = []
    visited = set()
    for r in d["rows"]:
        k = keys[r["slot"]]
        c = r["count"]
        if not set(k) <= active or (k, c) in visited:
            raise ValueError("Duplicate or inactive proposal")
        visited.add((k, c))
        a = {"label": label(k, required, truth, before, c), "failure": r["failure"]}
        if not r["failure"]:
            v = r["plan"]
            if named(v)[k] != c:
                raise ValueError("Lost constraint")
            s, info = mark(v, k)
            scores = r["values"]
            if abs(old["regret"] - v["regret"] - scores["fine"]) > 2e-5:
                raise ValueError("Cost changed")
            a.update(score=s, errors=info, values=scores)
        events.append(a)
    if not prior["rejected"] and sum(a["label"] == "fix" for a in events) != prior[
        "parts"
    ]["local"]["retained"].get("prefers_truth", 0):
        raise ValueError("Wrong local evidence")
    scores = {"height": same}
    counts = {"height": original}
    for k, b in d["selected"].items():
        if b == -2:
            scores[k], counts[k] = mark({"failure": "limit"})
        elif b == -1:
            scores[k], counts[k] = same, original
        else:
            scores[k], counts[k] = events[b]["score"], events[b]["errors"]
    plans = [same] + [r["score"] for r in events if not r["failure"]]
    scores["available"] = {m: max(p[m] for p in plans) for m in METRICS}
    return {
        **{k: prior[k] for k in ("group", "unseen", "novel", "missing")},
        "old_reject": int(bool(prior["rejected"])),
        "scores": scores,
        "counts": counts,
        "events": events,
        "selected": d["selected"],
    }


def describe(sub, g, key):
    items = [(r, e) for r in sub for e in r["events"] if e["label"] == key]
    solved = [(r, e) for r, e in items if not e["failure"]]
    z = [e["values"] for r, e in solved]
    return {
        "group": g,
        "type": key,
        "trials": len(items),
        "feasible": len(z),
        "infeasible": sum(e["failure"] == "infeasible" for _, e in items),
        "limit": sum(e["failure"] == "limit" for _, e in items),
        "prior_solved": sum(not r["old_reject"] for r, e in items),
        "net_positive": sum(x["net"] > pred.TOL for x in z),
        "two_branches": sum(
            x["net"] > max(x["global"], x["local"], 0.0) + pred.TOL for x in z
        ),
        "many_counts": sum(x["n_counts"] > 1 for x in z),
        "mask_loss": sum(x["mask"] < -pred.TOL for x in z),
        "address_loss": sum(x["own"] + x["rest"] < -pred.TOL for x in z),
        "graph_gain": sum(
            e["score"]["incidence"] > r["scores"]["height"]["incidence"]
            for r, e in solved
        ),
        "graph_loss": sum(
            e["score"]["incidence"] < r["scores"]["height"]["incidence"]
            for r, e in solved
        ),
        **{
            k: sum(e["errors"][k] for _, e in solved)
            for k in (
                "retained_other_fixed",
                "retained_other_broken",
                "extra_other_fixed",
                "extra_other_broken",
            )
        },
        **{k + "_milli": round(1000 * sum(x[k] for x in z)) for k in TERMS},
    }


def tables(rows):
    scores = []
    terms = []
    pairs = []
    counts = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42), ("missing", 26)):
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Wrong population")
        for k in ("fix", "break", "swap", "extra"):
            terms.append(describe(sub, g, k))
        for k in (*ARMS, "available"):
            s = [r["scores"][k] for r in sub]
            scores.append(
                {
                    "group": g,
                    "method": k,
                    "n": n,
                    **{m: sum(x[m] for x in s) for m in METRICS},
                }
            )
            if k == "available":
                continue
            items = [r["counts"][k] for r in sub if r["counts"][k] is not None]
            labels = [
                r["events"][r["selected"][k]]["label"]
                for r in sub
                if r["selected"].get(k, -1) >= 0
            ]
            counts.append(
                {
                    "group": g,
                    "method": k,
                    "valid": len(items),
                    "selected": len(labels),
                    **{
                        "focus_" + a: labels.count(a)
                        for a in ("fix", "break", "swap", "extra")
                    },
                    **{
                        m: sum(x[m] for x in items)
                        for m in (
                            *PARTS,
                            "wrong",
                            "retained_fixed",
                            "retained_broken",
                            "extra_fixed",
                            "extra_broken",
                            "retained_other_fixed",
                            "retained_other_broken",
                        )
                    },
                }
            )
        for method, control in [(k, "height") for k in (*pred.ARMS, "available")] + [
            ("agree", k) for k in ("focal", "net", "shift")
        ]:
            delta = np.array(
                [
                    [
                        int(r["scores"][method][m]) - int(r["scores"][control][m])
                        for m in METRICS
                    ]
                    for r in sub
                ]
            )
            stats = (
                cluster([r["group"] for r in sub], delta)
                if g == "all"
                else [{} for _ in METRICS]
            )
            for m, d, c in zip(METRICS, delta.T, stats, strict=True):
                pairs.append(
                    {
                        "group": g,
                        "method": method,
                        "control": control,
                        "metric": m,
                        "gain": int((d > 0).sum()),
                        "loss": int((d < 0).sum()),
                        **{
                            f: c.get(f, "")
                            for f in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    t = {(r["group"], r["method"]): r for r in scores}
    q = t["novel", "agree"]["incidence"]
    old = t["novel", "height"]["incidence"]
    gate = {
        "novel": int(
            q >= old + 2
            and q > max(t["novel", k]["incidence"] for k in ("net", "shift"))
        )
    }
    for m in ("incidence", "oriented", "named"):
        gate[m] = int(t["all", "agree"][m] >= t["all", "height"][m])
    gate["advance"] = int(all(gate.values()))
    gate["prioritize_proposals"] = int(t["novel", "available"]["incidence"] < old + 3)
    return {
        "count_challenge_" + k + ".csv": v
        for k, v in (
            ("scores", scores),
            ("terms", terms),
            ("pairs", pairs),
            ("counts", counts),
            ("gate", [gate]),
        )
    }


def run(root, paired, refs, receipt, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    prev = read(root / previous.STUDY / "protocol.json")
    m = read(root / "regional_fit/all/done.json")
    if not (
        cfg["spec"] == digest(pred.SPEC)
        and cfg["code"] == digest(Path(pred.__file__))
        and cfg["paired"] == prev["paired"] == digest(paired / "paired.json")
        and prev["refs"] == digest(refs)
        and prev["code"] == digest(Path(previous.__file__))
        and digest(root / "regional_fit/all/done.json") == pred.pred.base.fit.FIT
    ):
        raise ValueError("Changed sources")
    keys = list(map(tuple, m["keys"]))
    cohort = base.old.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "paired": cfg["paired"],
        "refs": prev["refs"],
        "archives": {
            pred.STUDY: receipt,
            pred.pred.base.STUDY: pred.pred.CONTROL,
            previous.STUDY: GRADE,
        },
        "modules": [
            digest(Path(v.__file__)) for v in (base, pred, pred.store, previous)
        ],
        "helpers": signature(
            (
                "grade_typed_links",
                "grade_conditional_links",
                "score_coupled_images",
                "stitch_topology",
                "cluster_plan_rules",
                "propose_bundle_graphs",
                "score_rule_recovery",
                "anonymous_pattern",
            )
        ),
    }

    def process(i, items, sig):
        return assess(items, sig, cohort[i - 1], keys)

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
