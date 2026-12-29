"""Trace initial and final joint passes at fixed generated sewing addresses."""

import argparse
import json
from collections import Counter
from pathlib import Path

from predict_stitch_program import digest, read
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import novel_realization as supplied
from experiments.structure import tuple_allocation as study
from sewable.gen.stitch_program import compact, expand

STUDY = "tuple_trace_v2"
SPEC = Path("docs/tuple-trace.md")
ARCHIVES = {
    study.STUDY: "36022f1e1b7a789e2436b27dce4d4d2920fec558723591c587ef9c39b6caaa3b",
    supplied.STUDY: "bee909ba7101b958e50aac5410d4534a0978009c45591a7e4c2a61e9ed3a5ce6",
}
store = study.store
old = study.base.old
MODEL = "coupled_image"
CATEGORIES = ("kind", "side", "amount", "close", "same")
ARMS = study.signed.ARMS


def discrepancy(pred, truth, length):
    if pred == truth:
        return "same"
    if not pred or not truth or pred[0] != truth[0]:
        return "kind"
    if pred[1] != truth[1]:
        return "side"
    scale = int(truth[0] == "ease")
    err = abs(pred[2] - truth[2]) * length / (scale + truth[2])
    return "amount" if err > 3 else "close"


def inspect(own, decl, truth, target):
    a = own["batch"][MODEL]
    b = decl["batch"][MODEL]
    g = a["drawing"]["geometry"]
    data = study.audit.structure(g)
    codes, links = study.transfer(data, target, truth)
    if codes != b["rules"]["image"] or data != study.audit.structure(
        b["drawing"]["geometry"]
    ):
        raise ValueError("Changed transfer")
    p = parse_output(compact(g), "geometry")[0]
    q = old.restore(p, **a["solutions"]["image"]["step"])
    held = expand(g, codes)
    failed = [j for j, op in enumerate(held) if old.residual(q, op) > 3]
    m = dict(links)
    events = []
    for (x, y, _), pred, correct in zip(
        data[1], a["rules"]["image"], codes, strict=True
    ):
        k, _, _, size = truth[old.pair(m[x], m[y])]
        events.append([k, discrepancy(pred, correct, size)])
    z = own["scores"][MODEL]["final"]
    if z["joint"] or not z["valid"]:
        raise ValueError("Changed autonomous population")
    return {
        "events": events,
        "failed": failed,
        "metrics": {
            "exact": int(
                study.audit.contour_key(*data) == study.audit.contour_key(*target)
            ),
            "own_self": z["self_pass"],
            "own_cut": 1 - z["t1_fail"],
            "own_complete": z["complete"],
            "own_verified": z["verified"],
            "held_pass": int(not failed),
            "held_bad": len(failed),
            "sites": len(held),
            "kind_wrong": int(any(v == "kind" for _, v in events)),
            "side_wrong": int(any(v == "side" for _, v in events)),
            "amount_wrong": int(any(v == "amount" for _, v in events)),
        },
    }


def evaluate(items, ref):
    row, prev = items
    if row["novel"] != prev["novel"]:
        raise ValueError("Population mismatch")
    if not row["novel"]:
        return {"novel": 0}
    gt = study.audit.reference(ref)
    truth = old.expected(*gt)
    target = study.audit.structure(json.loads(ref["geometry_text"]))
    rows = {}
    for arm, owner in row["arms"]["transfer"].items():
        decl = row["records"][owner]
        own = row["records"][row["arms"]["own"][arm]]
        z = decl["scores"][MODEL]
        before = z["raw"]["joint"]
        after = z["final"]["joint"]
        rows[arm] = {
            "before": before,
            "after": after,
            "both": before * after,
            "trace": inspect(own, decl, truth, target) if after else None,
        }
    return {
        "novel": 1,
        "arms": rows,
        "supplied": prev["scores"]["coupled_declared"]["final"]["joint"],
    }


def tables(rows):
    seq = [r for r in rows if r["novel"]]
    if len(seq) != 42:
        raise ValueError("Support")
    totals = []
    for a in (*ARMS, "union"):
        events = []
        for r in seq:
            q = [v for k, v in r["arms"].items() if a == "union" or k == a]
            vals = {k: int(any(t[k] for t in q)) for k in ("before", "after", "both")}
            events.append(
                {
                    **vals,
                    "available": int(bool(q)),
                    "overlap": vals["before"] * vals["after"],
                    "supplied": r["supplied"],
                    "shared": vals["after"] * r["supplied"],
                }
            )
        totals.append(
            {
                "arm": a,
                "n": len(seq),
                **{k: sum(t[k] for t in events) for k in events[0]},
            }
        )
    proposals = [z["trace"] for r in seq for z in r["arms"].values() if z["after"]]
    by_kind = []
    for kind in ("seam_equal", "ease", "gather"):
        hist = Counter(v for p in proposals for k, v in p["events"] if k == kind)
        by_kind.append(
            {
                "reference": kind,
                "n": sum(hist.values()),
                **{k: hist[k] for k in CATEGORIES},
            }
        )
    details = [
        {
            "proposals": len(proposals),
            **{
                k: sum(p["metrics"][k] for p in proposals)
                for k in proposals[0]["metrics"]
            },
        }
    ]
    return {
        "tuple_trace.csv": totals,
        "tuple_trace_errors.csv": by_kind,
        "tuple_trace_held.csv": details,
    }


def run(root, paired, refs, full, published):
    for m in (study, supplied):
        cfg = read(root / m.STUDY / "protocol.json")
        if (
            cfg["paired"] != digest(paired / "paired.json")
            or cfg["refs"] != digest(refs)
            or cfg["code"] != digest(Path(m.__file__))
        ):
            raise ValueError("Different sources")
    tag = {
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "code": digest(Path(__file__)),
        "refs": cfg["refs"],
        "paired": cfg["paired"],
        "modules": [
            digest(Path(m.__file__))
            for m in (study, supplied, study.signed, study.signed.distance, store)
        ],
        "helpers": signature(
            (
                "free_boundary_lengths",
                "audit_ordered_instructions",
                "score_stitch_program",
                "solve_local_seam_graph",
                "score_rule_recovery",
                "stitch_topology",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
