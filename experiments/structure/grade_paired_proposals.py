"""Attribute gains from selecting between two different free-form drawing generators."""

import argparse
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read

from experiments.structure import paired_proposals as draw

base = draw.base
store = draw.free.store
STUDY = "grade_paired_proposals"
GRADES = "1fd5c947e5c3e8bbffecf441b0cb71dd66c6773dc33368924212e1650bceaa50"
FIELDS = (
    "rejected",
    "unmatched",
    "complete",
    "cut",
    "t2",
    "strict",
    "verified",
    "own",
    "full_rule",
    "joint",
    "iou",
    "f1",
)
METRICS = ("t2", "verified", "joint", "iou", "f1")
POLICIES = ("lookup", "predicted")


def normalize(x, bits, raw=False):
    rejected = x["generation_rejected"]
    if (
        rejected != int(bits is None)
        or x.get("relation_rejected")
        or x.get("solver_failed")
    ):
        raise ValueError("Changed rejection")
    own = 0 if raw else x.get("self_pass", x.get("own"))
    if bits is not None and (
        bits["cut"] != x["t1_fail"]
        or own != bits["own"]
        or (not raw and x.get("self_bad", x.get("own_bad")) != bits["bad"])
    ):
        raise ValueError("Blind checks disagree with independent grade")
    z = {
        "rejected": rejected,
        "unmatched": int(not rejected and x["matched"] == 0),
        "cut": x["t1_fail"],
        "own": own,
        "iou": x["iou_ppm"] / 1e6,
        "f1": x["f1_ppm"] / 1e6,
        **{k: x[k] for k in ("complete", "t2", "strict", "verified")},
        **{k: 0 if raw else x[k] for k in ("full_rule", "joint")},
    }
    if (
        z["strict"] != z["complete"] * z["t2"]
        or z["verified"] > z["strict"]
        or z["joint"] != z["verified"] * z["full_rule"] * own
    ):
        raise ValueError("Endpoint mismatch")
    if rejected and any(z[k] for k in FIELDS[1:]):
        raise ValueError("Nonzero rejection")
    return z


def raw_score(x, verified):
    return {
        "generation_rejected": int(x["status"] == "generation_rejected"),
        "verified": int(verified),
        **{k: int(x[k]) for k in ("matched", "complete", "t1_fail", "strict", "t2")},
        **{k + "_ppm": round(float(x[k]) * 1e6) for k in ("iou", "f1")},
    }


def case(d, prior, grade, raw, passed, i):
    out = {}
    for label, (s, a) in draw.PAIRS.items():
        plan = d["decisions"][label]
        if draw.routes(plan["spatial"], plan["auto"]) != plan["routes"]:
            raise ValueError("Different route")
        out[label] = {}
        for policy in draw.methods(label):
            first = prior["scores"][s]["mode" if policy == "lookup" else policy]
            key = {"predicted": "emitted", "lookup": "procedure"}.get(policy, policy)
            name = a + "_" + key
            second = (
                raw_score(raw[i, a], name in passed)
                if policy == "raw"
                else grade["results"][name]
            )
            left = normalize(first, plan["spatial"][policy], policy == "raw")
            right = normalize(second, plan["auto"][policy], policy == "raw")
            out[label][policy] = {
                "values": [left, right],
                "pick": plan["routes"][policy],
                "ready": [
                    int(bool(plan[k][policy] and plan[k][policy]["pass"]))
                    for k in ("spatial", "auto")
                ],
            }
    return {**{k: prior[k] for k in ("group", "unseen", "novel")}, "pairs": out}


def choose(rows, family, policy, method, route=None):
    x = [r["pairs"][family] for r in rows]
    picks = [
        int(method == "only_auto")
        if method.startswith("only_")
        else v[route or policy]["pick"][method]
        for v in x
    ]
    scores = [v[policy]["values"][j] for v, j in zip(x, picks, strict=True)]
    return picks, {k: np.array([v[k] for v in scores]) for k in FIELDS}


def overlap(seq, metric):
    out = {
        "spatial": 0,
        "auto": 0,
        "both": 0,
        "union": 0,
        "miss": 0,
        "tie_ready": 0,
        "tie_failed": 0,
        "only_alt": 0,
    }
    for item in seq:
        a, b = (v[metric] for v in item["values"])
        out["spatial"] += a
        out["auto"] += b
        out["both"] += a * b
        out["union"] += max(a, b)
        if max(a, b) > item["values"][item["pick"]["spatial"]][metric]:
            out["miss"] += 1
            out[("tie_failed", "only_alt", "tie_ready")[sum(item["ready"])]] += 1
    if metric == "joint" and (out["only_alt"] or out["tie_failed"]):
        raise ValueError("Joint missed outside readiness tie")
    return out


def estimates(rows, items):
    keys = list(items)
    matrix = np.column_stack([items[k] for k in keys])
    bounds = cluster([r["group"] for r in rows], matrix)
    return [
        {
            **dict(zip(("a", "b", "metric"), k, strict=True)),
            "up": int(sum(d > 0)),
            "down": int(sum(d < 0)),
            **{
                m: ci[m]
                for m in (
                    "groups",
                    "positive",
                    "negative",
                    "delta_ppm",
                    "lo_ppm",
                    "hi_ppm",
                )
            },
        }
        for k, d, ci in zip(keys, matrix.T, bounds, strict=True)
    ]


def tables(rows):
    summaries, unions, contrasts = [], [], []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        sub = [r for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Cohort mismatch")
        data = {}

        def add(
            family, policy, method, route=None, *, sub=sub, data=data, group=group, n=n
        ):
            name = (
                f"{family}_{policy}_{method}" if not route else policy + "_via_" + route
            )
            pick, x = choose(sub, family, policy, method, route)
            data[name] = x
            summaries.append(
                {
                    "group": group,
                    "system": name,
                    "n": n,
                    "auto": sum(pick),
                    **{k: int(sum(x[k])) for k in FIELDS[:-2]},
                    **{k + "_ppm": round(1e6 * x[k].mean()) for k in FIELDS[-2:]},
                }
            )

        for pair in draw.PAIRS:
            for mode in draw.methods(pair):
                for method in ("only_spatial", "only_auto", "spatial", "auto"):
                    add(pair, mode, method)
                for k in ("verified", "joint"):
                    if mode == "raw" and k == "joint":
                        continue
                    seq = [r["pairs"][pair][mode] for r in sub]
                    unions.append(
                        {
                            "group": group,
                            "family": pair,
                            "policy": mode,
                            "metric": k,
                            "n": n,
                            "ready_both": sum(sum(z["ready"]) == 2 for z in seq),
                            "ready_neither": sum(sum(z["ready"]) == 0 for z in seq),
                            **overlap(seq, k),
                        }
                    )
        for p, q in (POLICIES, POLICIES[::-1]):
            add("learned", p, "spatial", q)
        main = "learned_predicted_spatial"
        lookup = "learned_lookup_spatial"
        changes = {}
        for target in (
            "learned_predicted_only_spatial",
            "learned_predicted_only_auto",
            lookup,
            "direct_lookup_spatial",
            "learned_equal_spatial",
            "direct_equal_spatial",
            "learned_raw_spatial",
            "direct_raw_spatial",
            "learned_predicted_auto",
        ):
            for k in METRICS:
                if k == "joint" and "_raw_" in target:
                    continue
                changes[main, target, k] = data[main][k] - data[target][k]
        for k in METRICS:
            a, b, c, d = [
                data[t][k]
                for t in (main, lookup, "predicted_via_lookup", "lookup_via_predicted")
            ]
            changes["execution", "attribution", k] = (a - d + c - b) / 2
            changes["route", "attribution", k] = (a - c + d - b) / 2
        contrasts.extend({"group": group, **v} for v in estimates(sub, changes))
    return {
        "two_proposal_scores.csv": summaries,
        "two_proposal_union.csv": unions,
        "two_proposal_pairs.csv": contrasts,
    }


def run(root, paired, val, adr, refs, receipt, full, published):
    blind = read(root / draw.STUDY / "protocol.json")
    control = read(root / "grade_supervision/protocol.json")
    hashes, get, raw, cases, texts, pop = base.load_sources(val, adr, refs)
    if not (
        blind["spec"] == digest(draw.SPEC)
        and blind["code"] == digest(Path(draw.__file__))
        and blind["draw8"] == hashes["draw8"]
        and blind["paired"] == digest(paired / "paired.json") == control["paired"]
        and control["refs"] == digest(refs)
    ):
        raise ValueError("Different corpus")
    tag = {
        "code": digest(Path(__file__)),
        "spec": blind["spec"],
        "sources": hashes,
        "references": digest(refs),
        "archives": {draw.STUDY: receipt, "grade_supervision": GRADES},
        "helpers": base.signature(
            (
                "cluster_plan_rules",
                "paired8_transfer",
                "score_stitch_program",
                "score_coupled_images",
            )
        ),
    }

    def process(i, items, sig):
        plan, prior = items
        obj, grade, idx = get(i)
        if plan["input8"] != idx["draw8"] or any(
            prior["input"][k] != plan["input"][k] for k in draw.ARCH
        ):
            raise ValueError("Proposal mismatch")
        passed = base.survivors(i, obj, grade, raw, cases[i - 1], texts, pop[i - 1])
        return case(plan, prior, grade, raw, passed, i)

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "val", "adr", "refs"):
        cli.add_argument(name, type=Path)
    cli.add_argument("receipt")
    for flag in ("--full", "--published"):
        cli.add_argument(flag, action="store_true")
    run(**vars(cli.parse_args()))
