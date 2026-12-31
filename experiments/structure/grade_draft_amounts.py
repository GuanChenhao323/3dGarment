"""Compare numerical selectors under cyclic and independently frozen geometric maps."""

import argparse
import json
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import draft_amounts as pred
from experiments.structure import grade_draft_projection as previous
from sewable.gen.stitch_program import compact, expand

audit = previous.audit
store = pred.store
reader = pred.reader
prior = previous.ceiling.prior
STUDY = "grade_role_amounts"
ARMS = ("median", *pred.ARMS)
METRICS = ("signed", "exact", "geometric")
ARCHIVES = {
    **pred.ARCHIVES,
    previous.base.STUDY: previous.CONTROL,
    previous.STUDY: "d12ca99010daf70c2b69a805a2df0c9c6671eab9ad4e0cb173974cb800ed07d5",
    pred.STUDY: "3640b1e712b8d3a1f74639389bf7f4262ea1f34f33e5abfaa4c0bd3dd43ce6e1",
}


def geometric_ceiling(local, p, score, base):
    if not base["full_side"] or base["full_rule"]:
        return base["full_rule"]
    # Distinct groups own disjoint stitch indices on the fixed map.
    hits = base["three"]
    for pos, opts in local.values():
        best = 0
        for candidate in opts[1:]:
            ops = list(p["operations"])
            for j, v in zip(pos, candidate, strict=True):
                ops[j] = v
            best = max(best, score(ops)["three"] - base["three"])
        hits += best
    if hits > len(p["operations"]):
        raise ValueError("Overlapping bundles")
    return int(hits == len(p["operations"]))


def assess(items, sig, ref, s, bank, menus):
    h, d, v, hist, before, trial = items
    if trial["input"] != {k: sig[k] for k in pred.ARCHIVES} or any(
        before["input"][k] != sig[k]
        for k in ARCHIVES
        if k not in (pred.STUDY, previous.STUDY)
    ):
        raise ValueError("Unaligned inputs")
    plan, entry = pred.role.archive.source([h, d], sig)
    obj = entry["drawing"]["geometry"]
    p = {**plan, "operations": v["commands"]["fused_graph"]}
    local = reader.variable(s, bank, menus, p)
    changes = trial["changed"]
    if bool(changes) != (plan["operations"] != p["operations"]):
        raise ValueError("Unexpected change")
    restricted = {k: o for k, o in local.items() if k[0] in changes}
    b = before["support"]["fused_graph"]
    original = before["scores"]["fused_graph"]
    tr = audit.as_trace(hist["proof"][d["owners"]["height"]]["initial"])[
        "correspondence"
    ]
    truth = audit.expected(*audit.reference(ref))

    def geometric(ops):
        return audit.score(truth, obj["stitches"], expand(obj, ops), tr)["all"]

    anchor = geometric(p["operations"])
    if (
        anchor["full_rule"] != original["full_rule"]
        or anchor["complete"] != original["complete"]
        or anchor["three"] != original["hits"]
    ):
        raise ValueError("Changed map")
    gain = bool(b["signed_donor"] and not before["support"]["height"]["signed_donor"])
    out = {k: before[k] for k in ("group", "novel", "unseen", "novel_signed")}
    out.update(
        gain=gain,
        relabeled=int(bool(changes)),
        eligible=int(bool(restricted)),
        complete=anchor["complete"],
        directed=anchor["full_side"],
        verified=original["verified"],
        joint=original["joint"],
        t2=original["t2"],
    )
    baseline = {
        "signed": b["program"],
        "exact": b["exact_program"],
        "geometric": anchor["full_rule"],
        "changed": 0,
    }
    scores = {"median": baseline}
    if not changes:
        return {**out, "scores": dict.fromkeys(ARMS, baseline)}
    if len(local) != trial["count"]:
        raise ValueError("Lost vectors")
    tgt = prior.annotated(
        previous.discrete.base.old.structure(json.loads(ref["geometry_text"])),
        truth=truth,
    )
    types = previous.discrete.prior
    targets = [prior.rings(tgt, t) for t in (True, False)]

    def check(ops):
        a = prior.annotated(types.support.named(p), ops=ops)
        return [
            prior.match(prior.rings(a, t), y)
            for t, y in zip((True, False), targets, strict=True)
        ]

    levels = check(p["operations"])
    if [int(x == 4) for x in levels] != [baseline["signed"], baseline["exact"]]:
        raise ValueError("Different cyclic result")
    cap = {}
    for scope, allowed in (("context", local), ("local", restricted)):
        upper = previous.ceiling.limits(
            p,
            allowed,
            tgt,
            {"values": dict(zip(("signed", "exact"), levels, strict=True))},
        )
        if scope == "context" and any(b[m] != upper[m] for m in upper):
            raise ValueError("Capacity drift")
        cap[scope] = {
            "signed": upper["signed"],
            "exact": upper["exact"],
            "geometric": geometric_ceiling(allowed, p, geometric, anchor),
        }
    cache = {compact(p["operations"]): baseline}
    for k in pred.ARMS:
        scope = k.split("_")[0]
        picks = trial["picks"][k]
        if scope == "local" and any(
            j and idx not in restricted for idx, j in zip(local, picks, strict=True)
        ):
            raise ValueError("Changed context")
        ops = reader.emit(local, picks, p)
        if ops != trial["commands"][k]:
            raise ValueError("Wrong command")
        key = compact(ops)
        if key not in cache:
            z = check(ops)
            if any(min(u, 3) != min(v, 3) for u, v in zip(z, levels, strict=True)):
                raise ValueError("Role drift")
            cache[key] = {
                "signed": int(z[0] == 4),
                "exact": int(z[1] == 4),
                "geometric": geometric(ops)["full_rule"],
                "changed": 1,
            }
        scores[k] = cache[key]
        if any(scores[k][m] > cap[scope][m] for m in METRICS):
            raise ValueError("Bound violation")
    return {**out, "scores": scores, "cap": cap}


def tables(rows):
    scores = []
    paired = []
    bounds = []
    for group, n in (
        ("all", 500),
        ("relabeled", 153),
        ("gain", 21),
        ("unseen", 111),
        ("novel", 42),
        ("novel_signed", 6),
    ):
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Population drift")
        for k in ARMS:
            scores.append(
                {
                    "group": group,
                    "arm": k,
                    "n": n,
                    **{
                        m: sum(r["scores"][k][m] for r in seq)
                        for m in (*METRICS, "changed")
                    },
                }
            )
        info = {
            "group": group,
            "n": n,
            **{
                m: sum(r[m] for r in seq)
                for m in (
                    "relabeled",
                    "eligible",
                    "complete",
                    "directed",
                    "verified",
                    "joint",
                    "t2",
                )
            },
        }
        for scope in pred.SCOPES:
            for m in METRICS:
                info[scope + "_" + m] = sum(
                    (r["cap"][scope] if r["relabeled"] else r["scores"]["median"])[m]
                    for r in seq
                )
        bounds.append(info)
        keys = [
            (k, c, m)
            for k in pred.ARMS
            for c in (
                ["median"]
                + (
                    [
                        "context_pair",
                        "context_proxy",
                        "context_ratio",
                        "context_separate",
                        "local_graph",
                    ]
                    if k == "context_graph"
                    else []
                )
            )
            for m in METRICS
        ]
        delta = np.asarray(
            [[r["scores"][k][m] - r["scores"][c][m] for k, c, m in keys] for r in seq]
        )
        ci = (
            cluster([r["group"] for r in seq], delta)
            if group == "all"
            else [None] * len(keys)
        )
        for (k, c, m), d, u in zip(keys, delta.T, ci, strict=True):
            paired.append(
                {
                    "group": group,
                    "arm": k,
                    "control": c,
                    "metric": m,
                    "gain": int(sum(d > 0)),
                    "loss": int(sum(d < 0)),
                    **{
                        p: u[p] if u else ""
                        for p in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                    },
                }
            )
    t = {r["arm"]: r for r in scores if r["group"] == "all"}
    a, b = t["context_graph"], t["median"]
    gate = {
        "signed": int(a["signed"] >= b["signed"] + 5),
        "controls": int(
            a["signed"]
            > max(t["context_" + k]["signed"] for k in pred.METHODS if k != "graph")
        ),
        "exact": int(a["exact"] >= b["exact"]),
        "geometric": int(a["geometric"] > b["geometric"]),
    }
    gate["advance"] = int(all(gate.values()))
    return {
        "draft_role_amounts_" + k + ".csv": v
        for k, v in (
            ("scores", scores),
            ("bounds", bounds),
            ("pairs", paired),
            ("gate", [gate]),
        )
    }


def run(root, paired, refs, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    old = read(root / previous.STUDY / "protocol.json")
    path = root / "regional_fit/all/done.json"
    file = root / reader.training.STUDY / "dictionary.json"
    if not (
        cfg["code"] == digest(Path(pred.__file__))
        and cfg["spec"] == digest(pred.SPEC)
        and old["code"] == digest(Path(previous.__file__))
        and old["refs"] == digest(refs)
        and cfg["paired"] == old["paired"] == digest(paired / "paired.json")
        and digest(path) == reader.old.BANK
        and digest(file) == reader.DICTIONARY
    ):
        raise ValueError("Input drift")
    m = read(path)
    s = reader.old.pred.decoder(m)
    menus = read(file)["books"]["minimax"]
    pop = previous.base.old.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "archives": ARCHIVES,
        "paired": cfg["paired"],
        "refs": old["refs"],
        "dictionary": reader.DICTIONARY,
        "bank": reader.old.BANK,
        "modules": [
            digest(Path(mod.__file__))
            for mod in (reader, pred, store, previous, previous.ceiling, prior)
        ],
        "helpers": signature(
            (
                "cluster_plan_rules",
                "grade_neutral_joint",
                "audit_ordered_instructions",
                "audit_ordered_bundles",
                "score_rule_recovery",
                "score_coupled_images",
            )
        ),
    }

    def process(i, items, sig):
        return assess(items, sig, pop[i - 1], s, m["bank"], menus)

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
