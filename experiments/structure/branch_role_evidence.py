"""Factorial sensitivity of conditional type and donor selection to image branches."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import call_type_errors as prev

wide, store, model = prev.wide, prev.store, prev.model
pred = wide.pred
STUDY = "branch_role_evidence"
SPEC = Path("docs/branch-role-evidence.md")
ARCHIVES = {
    prev.STUDY: "553db7354645379e41db2a918021ff192408c20b90ebf5142e75d3e71edc766a",
    wide.STUDY: prev.SCORES,
    wide.wide.STUDY: "2b0cc3357e7b27b677852c1926f797c7990f63dd37badec5dcac2eb348aaf236",
    wide.wide.depth.STUDY: wide.DEPTH,
}
ARMS = ("aligned", "local_shift", "global_shift", "joint_shift")


def evaluate(i, items, sig, ref, ctx, lib, scores):
    calls, graded, original, depth = items
    a = scores["height"][0]
    b = scores["shift"][0]
    if (
        not np.array_equal(a[i - 1], original["logits"])
        or calls["input"][wide.STUDY] != sig[wide.STUDY]
        or graded["input"][wide.wide.STUDY] != sig[wide.wide.STUDY]
        or graded["input"][wide.wide.depth.STUDY] != sig[wide.wide.depth.STUDY]
    ):
        raise ValueError("Image or lineage drift")
    if not calls["tested"]:
        return {"tested": 0}
    k = i - 1
    j = (k + 250) % 500
    obj = json.loads(ref["geometry_text"])
    required = model.reference_layout(obj)
    marks = model.annotated(
        model.structure(obj), truth=model.expected(*model.reference(ref))
    )
    d = depth["lists"]["greedy"]
    if d["sources"] != original["choices"]["greedy"]:
        raise ValueError("Different sources")
    rows = [{**z, "family": c["family"]} for c in calls["calls"] for z in c["rows"]]
    for arm, x in zip(ARMS, (a[k], b[k], b[j], a[j]), strict=True):
        result = wide.forced(
            ctx, lib, x.astype(float), d["sources"], required, marks, d["depth"]
        )
        if arm == "aligned" and result != graded["forced"]["greedy64"]:
            raise ValueError("Role replay changed")
        proof = result["proof"]
        selected = {
            key: lib[0][t - 1][key]
            for key, t in zip(sorted(required), proof["take"], strict=True)
        }
        plan = {
            "actions": model.compile_actions(selected),
            "slots": sorted(key[0] for key in selected if len(key) == 1),
        }
        p = model.annotated(model.named(plan), ops=proof["operations"])
        for r in rows:
            u, v = map(tuple, r["edge"])
            q = marks[1][u][2]
            y = p[1][u][2]
            if (
                q[0] != r["truth"]
                or p[1][u][0] != v
                or (arm == "aligned" and y[0] != r["pred"])
            ):
                raise ValueError("Changed segment")
            r[arm] = model.quality(y, q)
        if min(r[arm] for r in rows) != proof["score"]:
            raise ValueError("Different direction check")
    return {
        "tested": 1,
        "role": calls["role"],
        "supported": calls["supported"],
        "rows": rows,
    }


def tables(rows):
    effects = []
    totals = []
    for group, n in (("tested", 34), ("role", 28), ("supported", 24)):
        seq = [r["rows"] for r in rows if r.get(group)]
        if len(seq) != n:
            raise ValueError("Changed population")
        for m in ARMS:
            whole = {
                "group": group,
                "arm": m,
                "n": n,
                **{
                    key: sum(min(r[m] for r in v) >= z for v in seq)
                    for z, key in ((2, "kind"), (3, "direction"))
                },
            }
            totals.append(whole)
            for f in ("all", "both", *prev.source.FAMILIES):
                families = (
                    prev.source.FAMILIES
                    if f == "all"
                    else ("sleeve", "cuff")
                    if f == "both"
                    else (f,)
                )
                parts = [[r for r in v if r["family"] in families] for v in seq]
                flat = [r for v in parts for r in v]
                delta = [
                    sum(int(r["aligned"] >= 2) - int(r[m] >= 2) for r in v)
                    for v in parts
                ]
                effects.append(
                    {
                        "group": group,
                        "arm": m,
                        "family": f,
                        "n": len(flat),
                        "designs": sum(bool(v) for v in parts),
                        "kind": sum(r[m] >= 2 for r in flat),
                        "direction": sum(r[m] >= 3 for r in flat),
                        "gain": sum(r["aligned"] >= 2 > r[m] for r in flat),
                        "loss": sum(r[m] >= 2 > r["aligned"] for r in flat),
                        "net": sum(delta),
                        "better": sum(v > 0 for v in delta),
                        "worse": sum(v < 0 for v in delta),
                        "ties": delta.count(0),
                    }
                )
    [z] = [
        r
        for r in effects
        if r["group"] == "role" and r["family"] == "both" and r["arm"] == "local_shift"
    ]
    count = {r["arm"]: r["kind"] for r in totals if r["group"] == "role"}
    flags = {
        "segments": int(z["net"] >= 10),
        "designs": int(z["better"] > z["worse"]),
        "complete": int(count["aligned"] >= count["local_shift"]),
    }
    return {
        "branch_role_effects.csv": effects,
        "branch_role_totals.csv": totals,
        "branch_role_gate.csv": [{**flags, "advance": int(all(flags.values()))}],
    }


@torch.no_grad()
def run(
    features, data, serial, plain, paired, root, tower, cells, refs, full, published
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = read(root / prev.STUDY / "protocol.json")
    m, scores, h = pred.base.load_bank(
        root, features, data, serial, plain, tower, cells, pred.ctrl.PARENT
    )
    if (
        cfg["refs"] != digest(refs)
        or cfg["paired"] != h
        or h != digest(paired / "paired.json")
        or cfg["code"] != digest(Path(prev.__file__))
    ):
        raise ValueError("Different inputs")
    lib = model.training(
        data, paired, m, h, read(root / "height_fit/all/done.json")["bands"]
    )
    ctx = pred.Context(lib, m)
    pop = store.old.cohort(paired, refs)
    tag = {
        "archives": ARCHIVES,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "refs": cfg["refs"],
        "paired": h,
        "fit": pred.ctrl.PARENT,
        "modules": [
            digest(Path(m.__file__))
            for m in (model, pred, wide, prev, pred.base, store)
        ],
    }

    def process(i, items, sig):
        return evaluate(i, items, sig, pop[i - 1], ctx, lib, scores)

    if full:
        store.old.base.check(root / STUDY, "first")
    else:
        idx = {k: store.old.bind(root / k, v) for k, v in ARCHIVES.items()}
        count = 0
        for i in range(1, 501):
            items = [store.old.checked(root / k, v, i) for k, v in idx.items()]
            if items[0]["tested"]:
                process(i, items, {k: v[f"case_{i:03d}.json"] for k, v in idx.items()})
                count += 1
                if count == 4:
                    break
        if count != 4:
            raise ValueError("Missing pilot cases")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (*pred.base.fit.ARGS, "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
