"""Evaluate complete garment programs on the original independent signed matches."""

import argparse
import json
from pathlib import Path

import audit_ordered_amounts as axis
from audit_ordered_instructions import annotated, rings
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_command_state as original
from experiments.structure import grade_command_totals as prior
from experiments.structure import layout_scale_reach as reach
from experiments.structure import local_command_plans as pred

p = prior.p
old = prior.old
store = prior.store
STUDY = "grade_local_commands"
HISTORY = "e1952c0f54fa3120019beb5bc8e77dc6a20e558eb35f952086e91d2298038391"
BASE = ("mode", "emitted", "aligned", "shared")
ARMS = (*BASE, *pred.ARMS)
PAIRS = tuple(("visible", k) for k in ARMS if k != "visible") + tuple(
    (k, "shared") for k in pred.ARMS[1:]
)
METRICS = (*prior.METRICS, "scale")


def evaluate(items, sig, ref, reader, options, m):
    row, base, counts, hist, state = items
    key = p.pred.STUDY
    if (
        any(r["input"][key] != sig[key] for r in (row, counts, hist, state))
        or any(
            r["input"][pred.state.STUDY] != sig[pred.state.STUDY] for r in (row, hist)
        )
        or hist["input"][pred.state.COUNT] != sig[pred.state.COUNT]
        or set(row["outputs"]) != set(pred.ARMS)
    ):
        raise ValueError("Unpaired estimates")
    plan = base["plans"]["joint"]
    truth = old.expected(*old.reference(ref))
    desired = prior.counts(t[0] for t in truth.values())
    gt = annotated(old.old.structure(json.loads(ref["geometry_text"])), truth=truth)
    target = {k: rings(gt, k == "sewn") for k in ("exact", "sewn")}
    structure = {"exact": hist["exact"], "sewn": hist["signed"]}
    commands = {
        "mode": plan["mode"],
        "emitted": plan["operations"],
        "aligned": counts["outputs"]["aligned"],
        "shared": state["outputs"]["shared"],
        **row["outputs"],
    }
    results = {}
    changed = {}
    available = set()
    cache = {}
    for k, c in commands.items():
        if k in pred.ARMS and c != reader.emit(plan, row["choices"][k]):
            raise ValueError("Unrecognized refinement")
        encoded = json.dumps(c, sort_keys=True)
        if encoded not in cache:
            score = prior.judge(plan, c, target, desired, structure)
            ranks = (
                axis.solve(
                    {**plan, "operations": c}, "operations", target["sewn"], options, m
                )
                if hist["signed"]
                else [0, 0]
            )
            reach.cause(*ranks)
            if any(
                (ranks[0] >= j) != bool(score[f])
                for j, f in ((2, "kind"), (3, "donor"), (7, "full"))
            ):
                raise ValueError("Different correspondence score")
            available.add(ranks[1])
            cache[encoded] = {**score, "scale": int(ranks[0] >= 6)}
        results[k] = cache[encoded]
        if k in BASE and any(
            hist["scores"][k][f] != results[k][f] for f in prior.METRICS
        ):
            raise ValueError("Archived score mismatch")
        changed[k] = int(c != commands["shared"])
    if len(available) != 1:
        raise ValueError("Changed structural options")
    ceiling = available.pop()
    if (
        ceiling != hist["ceiling"]
        or row["fallback"]
        and any(changed[k] for k in pred.ARMS)
    ):
        raise ValueError("Capacity or fallback drift")
    return {
        **{
            k: hist[k]
            for k in ("group", "novel", "unseen", "new", "common", "signed", "exact")
        },
        "scores": results,
        "changed": changed,
        "ceiling": ceiling,
        "fallback": row["fallback"],
    }


def decision(t):
    v = t["all", "visible"]
    return [
        {
            "arm": "visible",
            "inspect": int(v["changed"] < 10),
            "advance": int(
                v["donor"] >= t["all", "shared"]["donor"] + 5
                and v["full"] > t["all", "aligned"]["full"]
                and all(
                    t["novel", "visible"][k] >= t["novel", "aligned"][k]
                    for k in ("donor", "full")
                )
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
                "available_donor": sum(r["ceiling"] >= 3 for r in seq),
                "available_scale": sum(r["ceiling"] >= 6 for r in seq),
                "available_median": sum(r["ceiling"] == 7 for r in seq),
                "fallback": sum(r["fallback"] for r in seq) if k in pred.ARMS else 0,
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
        "local_command_scores.csv": list(t.values()),
        "local_command_pairs.csv": pairs,
        "local_command_gate.csv": decision(t),
    }


def run(root, paired, refs, data, archive, full, published):
    cfg, bank = p.check(root, paired, refs)
    reader = pred.state.gen.Reader(bank)
    meta = read(root / pred.STUDY / "protocol.json")
    if (
        meta["code"] != digest(Path(pred.__file__))
        or cfg["paired"] != meta["paired"]
        or meta["spec"] != digest(pred.SPEC)
    ):
        raise ValueError("Source drift")
    m = read(root / "regional_fit/all/done.json")
    options = axis.inventory(m, axis.load_fit(root, data, {"paired": cfg["paired"]}))
    tag = {
        "axis": digest(root / "axis_fit/full.json"),
        "fit": axis.FIT,
        "code": digest(Path(__file__)),
        "spec": meta["spec"],
        "refs": cfg["refs"],
        "paired": cfg["paired"],
        "archives": {
            pred.STUDY: archive,
            p.pred.STUDY: p.PLANS,
            pred.state.COUNT: pred.state.SEALED,
            original.STUDY: HISTORY,
            pred.state.STUDY: pred.BASE,
        },
        "modules": [
            digest(Path(x.__file__))
            for x in (
                p,
                p.prior,
                old,
                store,
                pred,
                pred.state.gen,
                prior,
                original,
                reach,
            )
        ],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "audit_ordered_amounts",
                "audit_ordered_bundles",
                "fit_bundle_axis",
                "predict_bundle_axis",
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
        lambda i, items, sig: evaluate(items, sig, pop[i - 1], reader, options, m),
        tables,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        parser.add_argument(k, type=Path)
    parser.add_argument("archive")
    for k in ("full", "published"):
        parser.add_argument("--" + k, action="store_true")
    run(**vars(parser.parse_args()))
