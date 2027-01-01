"""Paired structural recovery, directional errors and conditional command support."""

import argparse
import json
from pathlib import Path

from audit_ordered_bundles import levels, options_for
from predict_stitch_program import digest, read
from score_anonymous_beam import shape
from typed_capacity import catalog

from experiments.structure import grade_count_prefix as grade
from experiments.structure import predict_panel_tail as draw

store = draw.store
STUDY = "panel_tail_grade"
TERMS = (
    "valid",
    "panels",
    "stitches",
    "both",
    "incidence",
    "sewn_order",
    "oriented",
    "exact",
    "kind",
    "directed",
    "full",
    "lookup_directed",
    "lookup_full",
)
SCORES = TERMS + ("possible_directed", "possible_full", "short", "excess")
PAIRS = (("incident", "height"), ("incident", "permuted"), ("permuted", "height"))
COMPARE = (
    "both",
    "incidence",
    "oriented",
    "exact",
    "kind",
    "directed",
    "full",
    "possible_directed",
    "possible_full",
)


def evaluate(items, sig, ref, bank):
    generated, hist = items
    if hist["input"][0] != generated["input"]["height_draw"]:
        raise ValueError("Wrong image")
    target = grade.structure(json.loads(ref["geometry_text"]))
    labels = grade.expected(*grade.reference(ref))
    truth = grade.rings(grade.annotated(target, truth=labels), True)
    counts = grade.counts(target, labels.values())
    result = {}
    for k in draw.ARMS:
        v = generated["plans"][k]
        s = grade.score({"code": [], "plan": v}, target, truth, counts)
        z = {m: s[m] for m in TERMS}
        n = len(v["stitches"]) if s["valid"] else counts[1]
        z.update(
            short=int(n < counts[1]),
            excess=int(n > counts[1]),
            possible_full=0,
            possible_directed=0,
        )
        if s["oriented"]:
            parts = grade.rings(
                grade.annotated(shape(v["actions"]), ops=v["operations"]), True
            )
            a, b, c = levels(parts, truth, options_for(v, bank))
            if (
                a != sum(s[m] for m in ("oriented", "kind", "directed", "full"))
                or not a <= b <= c
            ):
                raise ValueError("Different anonymous support")
            z.update(possible_full=int(b == 4), possible_directed=int(b >= 3))
        result[k] = z
    if any(
        result["height"][m] != hist["outputs"]["height"][m]
        for m in ("oriented", "exact", "incidence", "both", "valid")
    ):
        raise ValueError("Changed baseline")
    return {**{k: hist[k] for k in ("group", "unseen", "novel")}, "outputs": result}


def transitions(a, b):
    # a is the new policy. Assign both gains and losses to the earliest differing endpoint.
    if a["full"] == b["full"]:
        return "tie"
    which, other = ("gain", b) if a["full"] else ("loss", a)
    for level in ("oriented", "kind", "directed", "full"):
        if not other[level]:
            return which + "_" + level
    raise ValueError("Invalid transition")


def decision(t):
    def net(m, g="unseen", b="height"):
        return t[g, "incident"][m] - t[g, b][m]

    u = net("oriented")
    p = net("oriented", b="permuted")
    n = net("oriented", "novel")
    f = net("full", "all")
    v = net("full")
    return {
        "unseen_signed": u,
        "vs_permuted": p,
        "novel_signed": n,
        "all_full": f,
        "unseen_full": v,
        "replicate": int(u >= 4 and p > 0 and n > 0 and min(f, v) >= 0),
    }


def tables(rows):
    totals = {}
    pairs = []
    events = []
    for g, n in grade.SIZES.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Cohort drift")
        data = [r["outputs"] for r in seq]
        for k in draw.ARMS:
            totals[g, k] = {
                "group": g,
                "arm": k,
                "n": n,
                **{m: sum(v[k][m] for v in data) for m in SCORES},
            }
        for a, b in PAIRS:
            labels = [transitions(v[a], v[b]) for v in data]
            events.append(
                {
                    "group": g,
                    "arm": a,
                    "control": b,
                    "shared_signed": sum(
                        v[a]["oriented"] * v[b]["oriented"] for v in data
                    ),
                    **{
                        k: labels.count(k)
                        for k in ["tie"]
                        + [
                            f"{d}_{m}"
                            for d in ("gain", "loss")
                            for m in ("oriented", "kind", "directed", "full")
                        ]
                    },
                }
            )
        keys = [(a, b, m) for a, b in PAIRS for m in COMPARE]
        delta = [[v[a][m] - v[b][m] for a, b, m in keys] for v in data]
        stats = grade.cluster([v["group"] for v in seq], delta)
        for (a, b, m), d, t in zip(keys, zip(*delta, strict=True), stats, strict=True):
            pairs.append(
                {
                    "group": g,
                    "arm": a,
                    "control": b,
                    "metric": m,
                    "gain": d.count(1),
                    "loss": d.count(-1),
                    **{k: t[k] for k in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")},
                }
            )
    return {
        "panel_tail_scores.csv": list(totals.values()),
        "panel_tail_pairs.csv": pairs,
        "panel_tail_events.csv": events,
        "panel_tail_gate.csv": [decision(totals)],
    }


def run(root, paired, refs, receipt, full, published):
    meta = read(root / draw.STUDY / "protocol.json")
    hist = read(root / "height_grade/protocol.json")
    fit = root / "regional_fit/all/done.json"
    if not (
        digest(paired / "paired.json") == meta["paired"] == hist["paired"]
        and hist["refs"] == digest(refs)
        and meta["spec"] == digest(draw.fit.SPEC)
        and meta["code"] == digest(Path(draw.__file__))
        and meta["archives"]["height_draw"] == grade.OLD["height_draw"]
        and digest(fit) == draw.fit.height.FIT
    ):
        raise ValueError("Protocol drift")
    pop = grade.cohort(paired, refs)
    bank = catalog(read(fit))
    tag = {
        "code": digest(Path(__file__)),
        "spec": meta["spec"],
        "archives": {draw.STUDY: receipt, "height_grade": grade.OLD["height_grade"]},
        "paired": meta["paired"],
        "refs": hist["refs"],
        "fit": digest(fit),
        "scorer": digest(Path(grade.__file__)),
        "helpers": draw.dec.signature(
            (
                "typed_capacity",
                "audit_ordered_bundles",
                "score_anonymous_beam",
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "score_rule_recovery",
                "score_stitch_program",
                "cluster_plan_rules",
                "audit_sewn_order",
                "stitch_topology",
            )
        ),
    }

    def process(i, items, sig):
        return evaluate(items, sig, pop[i - 1], bank)

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    cli.add_argument("receipt")
    for k in ("--full", "--published"):
        cli.add_argument(k, action="store_true")
    run(**vars(cli.parse_args()))
