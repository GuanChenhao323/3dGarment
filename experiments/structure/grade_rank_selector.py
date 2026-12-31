"""Re-evaluate selected masks at paired fixed addresses and anonymous contours."""

import argparse
import json
from pathlib import Path

from audit_realized_graphs import named
from audit_sewn_order import levels, sewn
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_rank_donors as bound
from experiments.structure import predict_rank_selector as pred

prev = bound.prev
rt = bound.rt
STUDY = "rank_selector_grade"
HISTORY = "fb486dfa9270a2dbc3a46f424ebfd4010b2bcd297b54752e0146f0782a4c00d1"
POLICIES = ("source", *pred.model.POLICIES)
PAIRS = (
    *((k, "source") for k in POLICIES[1:]),
    ("common", "separate"),
    ("common", "shift"),
    ("subset", "common"),
    ("subset", "separate"),
    ("subset", "shift"),
)
LIMITS = {
    "source": "source",
    "common": "all16",
    "separate": "any",
    "subset": "one",
    "shift": "all16",
}


def evaluate(items, sig, ref):
    new, offers, original, caps, old = items
    if (
        any(
            new["input"][k] != sig[k]
            or caps["input"][k] != sig[k]
            or old["input"][k] != sig[k]
            for k in (pred.reader.STUDY, pred.reader.PLAN)
        )
        or caps["input"][prev.STUDY] != sig[prev.STUDY]
    ):
        raise ValueError("Signature mismatch")
    plan = original["plans"]["joint"]
    src = named(plan)
    masks, links = rt.ranks(src)
    goal = prev.base.prev.old.old.structure(json.loads(ref["geometry_text"]))
    truth = prev.base.prev.old.expected(*prev.base.prev.old.reference(ref))
    orient = rt.pairs(goal[1])
    scores = {}
    for k in POLICIES:
        edits = new["changes"][k] if k != "source" else {}
        out = dict(masks)
        ids = {i for _, i in edits.values()}
        if k != "separate" and len(ids) > 1:
            raise ValueError("Mixed changes")
        for p, ((n, row), i) in edits.items():
            d = offers["support"][p]
            if d["near"][d["ids"].index(i)] != row:
                raise ValueError("Unknown position offer")
            out[p] = (n, tuple(row))
        if ids and k in ("common", "shift"):
            j = next(iter(ids))
            for p, d in offers["support"].items():
                if j in d["ids"] and tuple(d["near"][d["ids"].index(j)]) != out[p][1]:
                    raise ValueError("Partial use of the selected training positions")
        layout = rt.render(out, links)
        measure = prev.base.measure(layout, plan, truth, orient)
        structure = levels(layout, goal)
        if (
            sewn(layout, True) != sewn(src, True)
            or structure["oriented"] != old["scores"]["source"]["oriented"]
        ):
            raise ValueError("Signed order changed")
        if any(measure[m] > caps["limits"][LIMITS[k]][m] for m in bound.METRICS):
            raise ValueError("Exceeded upper bound")
        record = {
            **measure,
            "changed": int(bool(edits)),
            "panels": len(edits),
            "moved": int(any(out[p][1] != masks[p][1] for p in edits)),
            "oriented": structure["oriented"],
            "exact": structure["exact"],
        }
        if k == "source" and any(
            v != old["scores"]["source"][m] for m, v in record.items() if m != "moved"
        ):
            raise ValueError("Source drift")
        scores[k] = record
    return {**{k: old[k] for k in ("group", "unseen", "novel")}, "scores": scores}


def tables(rows):
    totals = {}
    pairs = []
    for g, n in prev.base.prev.old.SUPPORT.items():
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Population")
        for k in POLICIES:
            tab = [r["scores"][k] for r in sub]
            totals[g, k] = {
                "group": g,
                "policy": k,
                "n": n,
                **{m: sum(v[m] for v in tab) for m in sorted(tab[0])},
            }
        for a, b in PAIRS:
            diff = [
                [r["scores"][a][m] - r["scores"][b][m] for m in prev.METRICS]
                for r in sub
            ]
            pairs.extend(
                {"group": g, "policy": a, "control": b, **q}
                for q in prev.base.prev.base.control.intervals(sub, prev.METRICS, diff)
            )
    gates = {}
    for k in ("common", "subset"):
        q = totals["all", k]
        gates[k] = int(
            all(
                q["named"] >= totals["all", c]["named"] + d
                for c, d in (("source", 3), ("shift", 1), ("separate", 3))
            )
            and totals["unseen", k]["named"] > totals["unseen", "source"]["named"]
            and all(q[m] >= totals["all", "source"][m] for m in ("complete", "exact"))
        )
    return {
        "rank_selector.csv": list(totals.values()),
        "rank_selector_pairs.csv": pairs,
        "rank_selector_gate.csv": [gates],
    }


def run(root, paired, refs, archive, full, published):
    cfg = read(root / bound.STUDY / "protocol.json")
    src = read(root / pred.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(bound.__file__))
        or cfg["paired"] != src["paired"]
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
        or src["code"] != digest(Path(pred.__file__))
        or src["spec"] != digest(pred.SPEC)
    ):
        raise ValueError("Invalid source")
    tag = {
        "code": digest(Path(__file__)),
        "spec": src["spec"],
        "paired": src["paired"],
        "refs": cfg["refs"],
        "modules": [
            digest(Path(m.__file__))
            for m in (
                prev,
                prev.base,
                prev.base.prev.base.control,
                rt,
                bound,
                pred,
                pred.store,
            )
        ],
        "helpers": signature(
            (
                "stitch_topology",
                "audit_sewn_order",
                "anonymous_pattern",
                "audit_realized_graphs",
                "score_anonymous_beam",
                "score_rule_recovery",
                "score_stitch_program",
                "cluster_plan_rules",
            )
        ),
        "archives": {
            pred.STUDY: archive,
            **src["archives"],
            bound.STUDY: HISTORY,
            prev.STUDY: bound.HISTORY,
        },
    }
    if full:
        pred.store.old.base.check(root / STUDY, "first")
    cohort = prev.base.prev.old.old.cohort(paired, refs)
    pred.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, cohort[i - 1]),
        tables,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    cli.add_argument("archive")
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
