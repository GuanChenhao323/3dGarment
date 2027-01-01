"""Evaluate the coverage of sealed training-derived count changes."""

import argparse
import json
from collections import Counter
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import count_transitions as pred
from experiments.structure import grade_count_challenge as previous
from experiments.structure.explain_forced_panel_groups import named

STUDY = "count_transitions_grade"
GRADE = "ffa504267602702da6c3da0168a44e53f844b4bb465dd79b5cbca85fcf0b5372"
base = previous.base
METRICS = (
    "valid",
    "stitches",
    "incidence",
    "oriented",
    "exact",
    "named",
    "exact_named",
)


def identify(before, after, index):
    return (
        sorted(
            [
                [index[k], before[k], after[k]]
                for k in set(before) | set(after)
                if before[k] != after[k]
            ]
        )
        if all(k in index for k in set(before) | set(after))
        else None
    )


def summarize(order, events, original, desired, previous_hit):
    chosen = [events[json.dumps(x)] for x in order[:3]]
    valid = [r for r in chosen if not r["failure"]]
    scores = {m: max([original[m]] + [r[m] for r in valid]) for m in METRICS}
    gained = not original["incidence"] and scores["incidence"]
    return {
        **scores,
        "eligible": len(order),
        "attempts": len(chosen),
        "compiled": len(valid),
        "infeasible": sum(r["failure"] == "infeasible" for r in chosen),
        "limit": sum(r["failure"] == "limit" for r in chosen),
        "in_bank": int(desired in order),
        "shortlist": int(desired in order[:3]),
        "realized": int(any(r["correct"] for r in valid)),
        "added": int(gained),
        "beyond": int(gained and not previous_hit),
        "joint": int(
            gained and any(r["incidence"] and r["changes"] >= 2 for r in valid)
        ),
        "new_signed": scores["oriented"] - original["oriented"],
        "first_gain": int(
            bool(chosen) and not original["incidence"] and chosen[0].get("incidence", 0)
        ),
        "first_loss": int(
            bool(chosen) and original["incidence"] and not chosen[0].get("incidence", 0)
        ),
    }


def assess(items, sig, ref, keys):
    d, h, prior = items
    raw = pred.pred.base.STUDY
    if d["input"][raw] != sig[raw] or prior["input"][raw] != sig[raw]:
        raise ValueError("Wrong pairing")
    old = h["plans"]["height"]
    target = base.old.structure(json.loads(ref["geometry_text"]))
    expected = base.expected(*base.reference(ref))
    before = named(old)
    truth = Counter(tuple(sorted((a[0], b[0]))) for a, b, _ in target[1])
    index = {tuple(sorted(k)): i for i, k in enumerate(keys) if len(k) == 2}
    if len(index) != sum(len(k) == 2 for k in keys):
        raise ValueError("Ambiguous keys")
    same = set(old["slots"]) == set(target[0])
    desired = identify(before, truth, index) if same else None

    def mark(plan):
        r = base.grade(plan, target, expected)
        if not r["valid"]:
            raise ValueError("Invalid compiled plan")
        return {
            **{m: r[m] for m in METRICS[:-1]},
            "exact_named": r["exact"] * r["named"],
        }

    original = mark(old)
    if original != prior["scores"]["height"]:
        raise ValueError("Changed baseline")
    events = {}
    for action, plan in zip(d["choices"], d["plans"], strict=True):
        failure = plan.get("failure", "")
        r = {"failure": failure}
        if not failure:
            if (
                plan["slots"] != old["slots"]
                or identify(before, named(plan), index) != action
            ):
                raise ValueError("Changed action")
            r.update(mark(plan), changes=len(action), correct=int(action == desired))
        elif failure not in ("infeasible", "limit"):
            raise ValueError("Unknown rejection")
        events[json.dumps(action)] = r
    if set(events) != {json.dumps(x) for k in pred.ARMS for x in d["order"][k][:3]}:
        raise ValueError("Wrong actions")
    hist = prior["scores"]["available"]["incidence"]
    results = {
        k: summarize(d["order"][k], events, original, desired, hist) for k in pred.ARMS
    }
    return {
        **{k: prior[k] for k in ("group", "unseen", "novel", "missing")},
        "height": original,
        "same": int(same),
        "needed": int(same and before != truth),
        "events": list(events.values()),
        "results": results,
    }


def tables(rows):
    main = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42), ("missing", 26)):
        sub = [r for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Split drift")
        for k in pred.ARMS:
            v = [r["results"][k] for r in sub]
            main.append(
                {
                    "group": group,
                    "method": k,
                    "n": n,
                    "same": sum(r["same"] for r in sub),
                    "needed": sum(r["needed"] for r in sub),
                    **{m: sum(x[m] for x in v) for m in v[0]},
                }
            )
    novel = {r["method"]: r for r in main if r["group"] == "novel"}
    gate = []
    for k, r in novel.items():
        eligible = r["added"] >= 3 and r["new_signed"] >= 2 and r["beyond"] >= 2
        gate.append(
            {
                "method": k,
                "eligible": int(eligible),
                "advance": int(
                    eligible
                    and (k == "single" or r["added"] > novel["single"]["added"])
                ),
            }
        )
    return {"count_transition_scores.csv": main, "count_transition_gate.csv": gate}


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
