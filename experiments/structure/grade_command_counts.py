"""Grade the frozen learned count predictions against the archived S320 controls."""

import argparse
import json
from pathlib import Path

from audit_ordered_instructions import annotated, rings
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_command_totals as prior
from experiments.structure import predict_command_counts as pred

p = prior.p
old = prior.old
store = prior.store
STUDY = "command_count_grade"
HISTORY = "e2f886884c85b5d462534f3a082b09c64390edb069276ae9bd074f4eea161e7b"
ARMS = (*prior.ARMS, *pred.ARMS)
PAIRS = (
    ("aligned", "type"),
    ("layout", "type"),
    ("aligned", "layout"),
    ("aligned", "shift"),
    ("aligned", "emitted"),
)
METRICS = prior.METRICS


def evaluate(items, sig, ref, reader):
    row, base, choices, hist = items
    key = p.pred.STUDY
    if any(r["input"][key] != sig[key] for r in (row, choices, hist)) or any(
        r["input"][pred.gen.STUDY] != sig[pred.gen.STUDY] for r in (row, hist)
    ):
        raise ValueError("Unpaired inputs")
    plan = base["plans"]["joint"]
    menus = reader.options(plan, choices["logits"])
    local, _, states = pred.gen.paths(menus)
    if reader.expand(plan, menus, local) != choices["type"]:
        raise ValueError("Control drift")
    truth = old.expected(*old.reference(ref))
    desired = prior.counts(t[0] for t in truth.values())
    gt = annotated(old.old.structure(json.loads(ref["geometry_text"])), truth=truth)
    target = {k: rings(gt, k == "sewn") for k in ("exact", "sewn")}
    structure = {"exact": hist["exact"], "sewn": hist["signed"]}
    results = dict(hist["scores"])
    changed = dict(hist["changed"])
    for k in pred.ARMS:
        c = row["outputs"][k]
        actual = prior.counts(op[0] if op else "seam_equal" for op in c)
        if actual not in states or (row["fallback"] and c != choices["type"]):
            raise ValueError("Unattainable command total")
        if not row["fallback"] and reader.expand(plan, menus, states[actual][2]) != c:
            raise ValueError("Different allocation")
        results[k] = prior.judge(plan, c, target, desired, structure)
        changed[k] = int(c != plan["operations"])
        if actual == desired and not row["fallback"] and results[k] != results["given"]:
            raise ValueError("Reference-count mismatch")
    return {
        **{
            k: hist[k]
            for k in (
                "group",
                "novel",
                "unseen",
                "new",
                "common",
                "signed",
                "exact",
                "infeasible",
            )
        },
        "scores": results,
        "changed": changed,
        "fallback": row["fallback"],
    }


def decision(t):
    z = t["all", "aligned"]

    def passes(arm):
        c = t["all", arm]
        return (
            z["kind"] >= c["kind"] + 5
            and z["donor"] >= c["donor"]
            and z["full"] >= c["full"]
            and t["novel", "aligned"]["kind"] >= t["novel", arm]["kind"]
        )

    return [
        {
            "arm": "aligned",
            "advance": int(passes("type") and passes("emitted")),
            "visual": int(
                z["kind"] > max(t["all", k]["kind"] for k in ("layout", "shift"))
            ),
        }
    ]


def tables(rows):
    t = {}
    pairs = []
    for g, n in p.GROUPS.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Cohort mismatch")
        for k in ARMS:
            t[g, k] = {
                "group": g,
                "arm": k,
                "n": n,
                "signed": sum(r["signed"] for r in seq),
                "exact": sum(r["exact"] for r in seq),
                "changed": sum(r["changed"][k] for r in seq),
                "fallback": sum(r["fallback"] for r in seq) if k in pred.ARMS else 0,
                "unavailable": sum(r["infeasible"] for r in seq) if k == "given" else 0,
                **{m: sum(r["scores"][k][m] for r in seq) for m in METRICS},
            }
        for a, b in PAIRS:
            diff = [
                [r["scores"][a][k] - r["scores"][b][k] for k in METRICS] for r in seq
            ]
            pairs.extend(
                {"group": g, "arm": a, "control": b, **d}
                for d in p.prior.a.control.intervals(seq, METRICS, diff)
            )
    return {
        "command_count_scores.csv": list(t.values()),
        "command_count_pairs.csv": pairs,
        "command_count_gate.csv": decision(t),
    }


def run(root, paired, refs, archive, full, published):
    cfg, bank = p.check(root, paired, refs)
    reader = pred.gen.Reader(bank)
    meta = read(root / pred.STUDY / "protocol.json")
    if (
        meta["code"] != digest(Path(pred.__file__))
        or cfg["paired"] != meta["paired"]
        or meta["spec"] != digest(pred.fit.SPEC)
    ):
        raise ValueError("Source drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": meta["spec"],
        "refs": cfg["refs"],
        "paired": cfg["paired"],
        "archives": {
            pred.STUDY: archive,
            p.pred.STUDY: p.PLANS,
            pred.gen.STUDY: pred.PLANS,
            prior.STUDY: HISTORY,
        },
        "modules": [
            digest(Path(x.__file__))
            for x in (p, p.prior, old, store, pred, pred.gen, prior)
        ],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "score_stitch_program",
                "score_rule_recovery",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = old.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1], reader),
        tables,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        parser.add_argument(k, type=Path)
    parser.add_argument("archive")
    for k in ("full", "published"):
        parser.add_argument("--" + k, action="store_true")
    run(**vars(parser.parse_args()))
