"""Check blind boundary positions and where the correct alternatives disappear."""

import argparse
import json
from pathlib import Path

from audit_realized_graphs import named
from audit_sewn_order import levels, sewn
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_rank_transfer as base
from experiments.structure import predict_rank_position as pred
from experiments.structure import rank_transfer as rt

STUDY = "rank_position_grade"
HISTORY = "c7edaca6d0a413e1bf9bc1231f41be21536a99c1cddb3d2f296a859085e87168"
POLICIES = ("source", *pred.model.POLICIES)
PAIRS = (
    *((a, "source") for a in POLICIES[1:]),
    ("role", "partner"),
    ("role", "mode"),
    ("role", "shift"),
    ("partner", "image"),
)
METRICS = (*base.METRICS[:6], "oriented", "exact")


def evaluate(items, sig, ref):
    data, original, old, hist = items
    if any(r["input"][pred.PLAN] != sig[pred.PLAN] for r in (data, old, hist)):
        raise ValueError("Plan drift")
    plan = original["plans"]["joint"]
    original_layout = named(plan)
    src = rt.ranks(original_layout)
    masks, links = src
    target = base.prev.old.old.structure(json.loads(ref["geometry_text"]))
    truth = base.prev.old.expected(*base.prev.old.reference(ref))
    orient = rt.pairs(target[1])
    target_order = rt.ranks(target)
    prior = old["results"]["joint"]
    bound = prior["limits"]
    expected = hist["scores"]["joint"]
    active = rt.active(masks)
    if set(active) != set(data["support"]):
        raise ValueError("Missing slot")
    support = {
        "active": len(active),
        "unsupported": sum(not z["pool"] for z in data["support"].values()),
    }
    for level in ("pool", "near"):
        allowed = bound["rank"] and all(
            masks[p][1] == target_order[0][p][1]
            or list(target_order[0][p][1]) in data["support"][p][level]
            for p in active
        )
        support[level] = int(allowed)
        for m in ("roles", "named", "mode_named"):
            support[level + "_" + m] = int(allowed) * bound["rank_" + m]
    if support["near"] > support["pool"] or support["near_named"] < expected["named"]:
        raise ValueError("Retrieval bound")
    scores = {}
    for k in POLICIES:
        edits = {} if k == "source" else data["edits"][k]
        out = dict(masks)
        for p, ((n, indices), i) in edits.items():
            t = data["support"][p]
            ids = t["shift"] if k == "shift" else t["ids"]
            if (
                i not in ids
                or indices not in t["pool"]
                or (k != "shift" and indices != t["near"][ids.index(i)])
            ):
                raise ValueError("Invalid reader support")
            out[p] = (n, tuple(indices))
        layout = rt.render(out, links)
        if sewn(layout, True) != sewn(original_layout, True):
            raise ValueError("Changed signed contour")
        record = base.measure(layout, plan, truth, orient)
        structure = levels(layout, target)
        if structure["oriented"] != expected["oriented"]:
            raise ValueError("Wrong order")
        if k == "source" and (
            any(v != prior["scores"][k][m] for m, v in record.items())
            or structure["exact"] != expected["exact"]
        ):
            raise ValueError("Source mismatch")
        prefix = "pool" if k == "shift" else "near"
        if record["complete"] > support[prefix] or any(
            record[m] > support[prefix + "_" + m]
            for m in ("roles", "named", "mode_named")
        ):
            raise ValueError("Exceeded candidate limit")
        scores[k] = {
            **record,
            "changed": int(bool(edits)),
            "panels": len(edits),
            "larger": sum(out[p][0] > masks[p][0] for p in edits),
            "oriented": structure["oriented"],
            "exact": structure["exact"],
        }
    return {
        **{k: old[k] for k in ("group", "unseen", "novel")},
        "scores": scores,
        "support": support,
    }


def gates(t):
    def eligible(p):
        s = t["all", "source"]
        v = t["all", p]
        return (
            v["named"] >= s["named"] + 3
            and t["unseen", p]["named"] > t["unseen", "source"]["named"]
            and v["complete"] >= s["complete"]
            and v["exact"] >= s["exact"]
        )

    role = t["all", "role"]["named"]
    primary = eligible("role") and all(
        role >= t["all", k]["named"] + d
        for k, d in (("partner", 3), ("mode", 3), ("shift", 1))
    )
    backup = (
        eligible("partner")
        and t["all", "partner"]["named"] >= t["all", "image"]["named"] + 3
    )
    return {"role": int(primary), "partner": int(not primary and backup)}


def tables(rows):
    scores = {}
    pairs = []
    support = []
    for g, n in base.prev.old.SUPPORT.items():
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Population drift")
        support.append(
            {
                "group": g,
                "n": n,
                **{k: sum(r["support"][k] for r in sub) for k in sub[0]["support"]},
            }
        )
        for k in POLICIES:
            tab = [r["scores"][k] for r in sub]
            scores[g, k] = {
                "group": g,
                "policy": k,
                "n": n,
                **{m: sum(v[m] for v in tab) for m in sorted(tab[0])},
            }
        for a, b in PAIRS:
            diff = [
                [r["scores"][a][m] - r["scores"][b][m] for m in METRICS] for r in sub
            ]
            pairs.extend(
                {"group": g, "policy": a, "control": b, **v}
                for v in base.prev.base.control.intervals(sub, METRICS, diff)
            )
    return {
        "rank_position.csv": list(scores.values()),
        "rank_position_support.csv": support,
        "rank_position_pairs.csv": pairs,
        "rank_position_gate.csv": [gates(scores)],
    }


def run(root, paired, refs, archive, full, published):
    cfg = read(root / base.STUDY / "protocol.json")
    new = read(root / pred.STUDY / "protocol.json")
    if (
        new["paired"] != cfg["paired"]
        or digest(paired / "paired.json") != cfg["paired"]
        or digest(refs) != cfg["refs"]
        or digest(Path(base.__file__)) != cfg["code"]
        or digest(Path(pred.__file__)) != new["code"]
        or digest(pred.SPEC) != new["spec"]
    ):
        raise ValueError("Archive drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": new["spec"],
        "paired": new["paired"],
        "refs": cfg["refs"],
        "archives": {
            pred.STUDY: archive,
            **new["archives"],
            base.STUDY: HISTORY,
            base.prev.STUDY: base.HIST,
        },
        "modules": [
            digest(Path(m.__file__))
            for m in (
                pred,
                pred.model,
                base,
                base.prev,
                base.prev.base.control,
                rt,
                pred.store,
            )
        ],
        "helpers": signature(
            (
                "audit_sewn_order",
                "audit_realized_graphs",
                "score_anonymous_beam",
                "score_rule_recovery",
                "score_stitch_program",
                "cluster_plan_rules",
                "stitch_topology",
                "anonymous_pattern",
            )
        ),
    }
    if full:
        pred.store.old.base.check(root / STUDY, "first")
    cohort = base.prev.old.old.cohort(paired, refs)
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
    for key in ("root", "paired", "refs"):
        cli.add_argument(key, type=Path)
    cli.add_argument("archive")
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
