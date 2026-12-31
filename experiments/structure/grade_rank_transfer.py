"""Score blind transfers and the uniquely forced occupied positions separately."""

import argparse
import json
from pathlib import Path

from audit_realized_graphs import named
from predict_stitch_program import digest, read
from score_rule_recovery import agreement
from seam_fragments import signature

from experiments.structure import grade_endpoint_supervision as prev
from experiments.structure import predict_rank_transfer as blind
from experiments.structure import rank_transfer as rt

STUDY = "rank_transfer_grade"
HIST = "9d68223e7c7c346ef587aa829c3937e12cb79c6847618d84050add04e739010e"
METRICS = (
    "complete",
    "flip",
    "roles",
    "named",
    "mode_roles",
    "mode_named",
    "match",
    "side_hits",
    "hits",
    "mode_sides",
    "mode_hits",
)


def measure(layout, plan, truth, oriented):
    _, links = layout
    edges = rt.pairs(links)
    if len(edges) != len(links) or truth.keys() != oriented.keys():
        raise ValueError("Seam identity drift")
    same = edges.keys() == truth.keys()
    out = {
        "complete": int(same),
        "flip": int(edges == oriented),
        "match": len(edges.keys() & truth.keys()),
    }
    for field, pre in (("operations", ""), ("mode", "mode_")):
        sides = hits = 0
        for (a, b, _), op in zip(links, plan[field], strict=True):
            key = tuple(sorted((a, b)))
            if key not in truth:
                continue
            kind, donor, value, length = truth[key]
            if op == 0:
                request = ("seam_equal", a, b)
            else:
                t, side, v = op
                if side not in (0, 1) or t not in ("ease", "gather"):
                    raise ValueError("Invalid command")
                request = (t, (a, b)[side], (b, a)[side], v)
            check = agreement(kind, value, length, request, donor)
            sides += check.get("side", 0)
            hits += check.get("three", 0)
        out[pre + "roles"] = int(same and sides == len(truth))
        out[pre + "named"] = int(same and hits == len(truth))
        out["mode_sides" if pre else "side_hits"] = sides
        out[pre + "hits"] = hits
    return out


def evaluate(items, sig, ref):
    change, new, base, hist = items
    if any(
        change["input"][k] != sig[k] or hist["input"][k] != sig[k]
        for k in blind.ARCHIVES
    ):
        raise ValueError("Inconsistent input")
    target = prev.old.old.structure(json.loads(ref["geometry_text"]))
    truth = prev.old.expected(*prev.old.reference(ref))
    target_order = rt.ranks(target)
    orient = rt.pairs(target[1])
    plans = blind.inputs([new, base])
    results = {}
    for k, plan in plans.items():
        source = rt.ranks(named(plan))
        masks, links = source
        proposals = {
            v: {**masks, **{p: (n, tuple(row)) for p, (n, row) in edits.items()}}
            for v, edits in change["changes"][k].items()
        }
        scores = {}

        def check(layout, plan=plan):
            return measure(layout, plan, truth, orient)

        for policy, proposal in proposals.items():
            layout = rt.render(proposal, links)
            scores[policy] = {
                **check(layout),
                "changed": int(proposal != masks),
                "moved": int(any(proposal[p][1] != row[1] for p, row in masks.items())),
            }
        original = scores["source"]
        if (
            any(original[m] != hist["scores"][k][m] for m in METRICS if m != "flip")
            or original["changed"]
        ):
            raise ValueError("Archived named result changed")
        bounds = rt.limits(source, target_order, proposals)
        caps = ("complete", "flip", "roles", "named", "mode_named")
        oracle = (
            check(rt.forced(source, target_order))
            if bounds["rank"]
            else dict.fromkeys(caps, 0)
        )
        if oracle["complete"] != bounds["rank"]:
            raise ValueError("Rank certificate failed")
        for c in ("rank", "fixed", "menu"):
            for m in caps[1:]:
                bounds[c + "_" + m] = bounds[c] * oracle[m]
        for policy, score in scores.items():
            if any(
                score[m] > bounds["menu" + ("_" + m if m != "complete" else "")]
                for m in caps
            ):
                raise ValueError("Prediction exceeds menu")
        if original["complete"] > bounds["fixed"]:
            raise ValueError("Original exceeds fixed capacity")
        results[k] = {"scores": scores, "limits": bounds}
    return {**{k: hist[k] for k in ("group", "unseen", "novel")}, "results": results}


def tables(rows):
    totals = {}
    limits = {}
    pairs = []
    for g, n in prev.old.SUPPORT.items():
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Population drift")
        for arm in rt.ARMS:
            records = [r["results"][arm] for r in sub]
            keys = {"group": g, "arm": arm}
            lim = [v["limits"] for v in records]
            limits[g, arm] = {
                **keys,
                "n": n,
                **{k: sum(r[k] for r in lim) for k in lim[0]},
            }
            for policy in ("source", "vote", *(a for a in rt.ARMS if a != arm)):
                tab = [v["scores"][policy] for v in records]
                totals[g, arm, policy] = {
                    **keys,
                    "policy": policy,
                    "n": n,
                    **{
                        k: sum(r[k] for r in tab)
                        for k in (*METRICS, "changed", "moved")
                    },
                }
                if policy == "source":
                    continue
                diff = [
                    [q[m] - v["scores"]["source"][m] for m in METRICS[:6]]
                    for q, v in zip(tab, records, strict=True)
                ]
                pairs.extend(
                    {**keys, "policy": policy, **r}
                    for r in prev.base.control.intervals(sub, METRICS[:6], diff)
                )

    def gain(g, k):
        return limits[g, "joint"][k + "_named"] - totals[g, "joint", "source"]["named"]

    def delta(g, k):
        return totals[g, "joint", "vote"][k] - totals[g, "joint", "source"][k]

    menu = gain("all", "menu") >= 5 and gain("unseen", "menu") >= 1
    broad = gain("all", "rank") >= 10 and gain("unseen", "rank") >= 2
    vote = (
        menu
        and delta("all", "named") >= 3
        and delta("unseen", "named") >= 1
        and all(delta("all", m) >= 0 for m in ("complete", "flip"))
    )
    return {
        "rank_transfers.csv": list(totals.values()),
        "rank_transfer_limits.csv": list(limits.values()),
        "rank_transfer_pairs.csv": pairs,
        "rank_transfer_gate.csv": [
            {"broad": int(broad), "menu": int(menu), "draw": int(vote)}
        ],
    }


def run(root, paired, refs, archive, full, published):
    cfg = read(root / prev.STUDY / "protocol.json")
    check = read(root / blind.STUDY / "protocol.json")
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
        or cfg["code"] != digest(Path(prev.__file__))
        or check["code"] != digest(Path(blind.__file__))
        or check["spec"] != digest(blind.SPEC)
        or check["modules"][0] != digest(Path(rt.__file__))
    ):
        raise ValueError("Protocol mismatch")
    tag = {
        "code": digest(Path(__file__)),
        "spec": check["spec"],
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "archives": {blind.STUDY: archive, **blind.ARCHIVES, prev.STUDY: HIST},
        "modules": [
            digest(Path(m.__file__))
            for m in (prev, prev.base.control, prev.old, blind, rt, blind.store)
        ],
        "helpers": signature(
            (
                "audit_realized_graphs",
                "score_anonymous_beam",
                "score_rule_recovery",
                "score_stitch_program",
                "cluster_plan_rules",
                "stitch_topology",
            )
        ),
    }
    if full:
        blind.store.old.base.check(root / STUDY, "first")
    cohort = prev.old.old.cohort(paired, refs)
    blind.store.stage(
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
