"""Grade sealed identity decisions against independent target patterns."""

import argparse
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read

from experiments.structure import grade_protect_raw as prev
from experiments.structure import local_identity as src

base = src.base
store = src.free.store
m = prev.m
STUDY = "local_identity_audit"
CONTROL = "204b5fafda711875bf4c753c5310d23b01b912932c84da7413678b051b3399e5"
GROUPS = "6c061506d8f92ba71b789b04324871588c7ec7d2b92744f5d4072d669ee621bd"
MODES = ("least", "whole", "local")
READERS = src.safe.READERS
FIELDS = prev.FIELDS


def assess(decision, baseline, text, item, history, ref, choice, prior):
    if decision is None:
        if baseline or "invalid" not in item:
            raise ValueError("Changed rejection")
        return None
    out = {}
    cache = {}
    if any(d["alerts"] for d in decision.values()):
        p = base.parse_output(text, "program")[0]
        target = base.reference(ref)
        links = history["proof"]["program"]["initial"]
        refs = m.recover(p, target[0], m.rule.expected(*target), links)
        start = m.evaluate(p, refs)
        states = {k: base.reconstruct(p, item["variants"], k) for k in READERS}
    for k in READERS:
        plan = decision[k]
        before = baseline[k]["least"]
        if before[FIELDS.index("own")] != plan["own"]:
            raise ValueError("Changed compliance")
        arm = {mode: before for mode in MODES}
        out[k] = {
            **arm,
            "trigger": int(bool(plan["alerts"])),
            "fallback": plan.get("fallback", ""),
            "steps": plan.get("steps", 0),
            "partial": int(bool(plan.get("keep"))),
        }
        if not plan["alerts"]:
            continue
        z = src.original(p, states, k, choice, prior)
        if plan["own"] or src.alerts(p, z) != plan["alerts"]:
            raise ValueError("Changed trigger")
        q = src.proj.restore(p, z, {tuple(v) for v in plan["keep"]})
        if src.alerts(p, q) or any(
            src.safe.losses(p, q, v[1])[1] for v in states.values()
        ):
            raise ValueError("Broken protection")
        for mode, result in (("whole", p), ("local", q)):
            key = base.compact(
                {n: a.vertices.tolist() for n, a in result.panels.items()}
            )
            if key not in cache:
                cache[key] = prev.rescore(
                    text, item, p, result, target, links, refs, start
                )
            rows, proof, total = cache[key]
            x = rows[k]
            t = history["results"]["program_" + k]
            if any(
                t[l] != x[l]
                for l in (
                    "correct",
                    "full_rule",
                    "matched",
                    "complete",
                    "n_pred",
                    "n_gt",
                )
            ) or x["own_bad"] != int(sum(src.proj.errors(result, states[k][1]) > 3)):
                raise ValueError("Different program")
            out[k][mode] = prev.old.vector(x, total)
            out[k][mode + "_proof"] = proof
    return out


def tables(rows):
    if len(rows) != 500 or sum(r["result"] is None for r in rows) != 32:
        raise ValueError("Population drift")
    scores, pairs = [], []
    labels = [r["group"] for r in rows]
    for k in READERS:
        seq = [r["result"][k] if r["result"] else None for r in rows]
        metrics = {}
        for mode in MODES:
            a = np.array([x[mode] if x else np.zeros(len(FIELDS)) for x in seq])
            metrics[mode] = a
            v = dict(zip(FIELDS, a.sum(0), strict=True))
            scores.append(
                {
                    "reader": k,
                    "mode": mode,
                    "n": len(seq),
                    "reject": seq.count(None),
                    "changed": sum(x["trigger"] for x in seq if x)
                    if mode != "least"
                    else 0,
                    "partial": sum(x["partial"] for x in seq if x)
                    if mode == "local"
                    else 0,
                    "limit": sum(x["fallback"] == "limit" for x in seq if x)
                    if mode == "local"
                    else 0,
                    "veto": sum(x["fallback"] not in ("", "limit") for x in seq if x)
                    if mode == "local"
                    else 0,
                    "solves": sum(x["steps"] for x in seq if x)
                    if mode == "local"
                    else 0,
                    **{l: int(v[l]) for l in FIELDS if l not in ("iou", "f1", "saved")},
                    "iou_ppm": round(v["iou"] * 2000),
                    "f1_ppm": round(v["f1"] * 2000),
                    "saved_um": round(v["saved"] * 1000),
                }
            )
        for a, b in (("local", "least"), ("whole", "least"), ("local", "whole")):
            d = metrics[a] - metrics[b]
            for j, bounds in enumerate(cluster(labels, d)):
                col = d[:, j]
                pairs.append(
                    {
                        "reader": k,
                        "a": a,
                        "b": b,
                        "metric": FIELDS[j],
                        "up": int(sum(col > 0)),
                        "down": int(sum(col < 0)),
                        **{
                            l: bounds[l]
                            for l in (
                                "groups",
                                "positive",
                                "negative",
                                "delta_ppm",
                                "lo_ppm",
                                "hi_ppm",
                            )
                        },
                    }
                )
    return {"local_identity_scores.csv": scores, "local_identity_pairs.csv": pairs}


def run(root, val, adr, refs, receipt, full, published):
    hashes, get, _, cases, texts, truth = base.load_sources(val, adr, refs)
    pred = read(root / src.STUDY / "protocol.json")
    if (
        pred["code"] != digest(Path(src.__file__))
        or pred["spec"] != digest(src.SPEC)
        or pred["draw"] != hashes["draw8"]
        or read(root / prev.STUDY / "protocol.json")["sources"] != hashes
    ):
        raise ValueError("Archive drift")
    tag = {
        "code": digest(Path(__file__)),
        "archives": {
            src.STUDY: receipt,
            prev.STUDY: CONTROL,
            **src.ARCH,
            "contact_numbers_grade": GROUPS,
        },
        "sources": hashes,
        "spec": digest(src.SPEC),
        "dependencies": [
            digest(Path(y.__file__))
            for y in (prev, prev.old, m, m.prev.grade, base, src)
        ],
    }

    def process(i, items, sig):
        plan, grade, choice, prior, group = items
        draw, history, _ = get(i)
        ref = truth[i - 1]
        if (
            any(
                cases[i - 1][k] != ref[k] for k in ("design_id", "garment_id", "images")
            )
            or grade["input"][0] != sig[src.safe.STUDY]
            or plan["input"] != {k: sig[k] for k in src.ARCH}
        ):
            raise ValueError("Rank mismatch")
        result = assess(
            plan["decision"],
            grade["result"],
            texts["program"][i - 1],
            draw["drawings"]["program"],
            history,
            ref,
            choice,
            prior,
        )
        return {"group": group["group"], "result": result}

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "val", "adr", "refs"):
        cli.add_argument(name, type=Path)
    cli.add_argument("receipt")
    for flag in ("--full", "--published"):
        cli.add_argument(flag, action="store_true")
    run(**vars(cli.parse_args()))
