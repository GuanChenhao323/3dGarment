"""Evaluate instructions on the original unmodified S329 generated drawing."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_boundary_geometry as old
from experiments.structure import grade_graph_proposals as compare
from experiments.structure import predict_description_commands as pred
from sewable.gen.stitch_program import expand

STUDY = "grade_description_commands"
store = pred.store
audit = old.audit
ARMS = pred.ARMS
FIELDS = ("full_rule", "hits", "plain_hits", "ease_hits", "gather_hits")
ARCHIVES = {
    old.STUDY: "d2c524d9572a07b998d2e8c07093702bb3bae47f1c81189fb9fef5ab7d0ea284",
    old.pred.STUDY: "c9ef49ca4d9d9843587039430f9128fdea83f981bd6e675f2099159a2cdd7c03",
    pred.original.STUDY: pred.CONTROL,
}


def evaluate(items, sig, ref):
    new, original, raw, source = items
    if (
        any(
            z["input"][pred.original.STUDY] != sig[pred.original.STUDY]
            for z in (new, original, raw)
        )
        or original["input"][old.pred.STUDY] != sig[old.pred.STUDY]
    ):
        raise ValueError("Different prediction")
    d = raw["drawing"]
    if (
        d["status"] != "ok"
        or d["geometry"]["stitches"] != source["plans"]["joint"]["stitches"]
    ):
        raise ValueError("Stitch order changed")
    obj = d["geometry"]
    gt = audit.reference(ref)
    truth = audit.expected(*gt)
    _, tr, _ = audit.initial(d, *gt, None)
    links = audit.as_trace(tr)["correspondence"]
    out = {}
    for k in ARMS:
        codes = new["rules"][k]
        r = audit.score(truth, obj["stitches"], expand(obj, codes), links)
        a = r["all"]
        z = {
            "full_rule": a["full_rule"],
            "hits": a["three"],
            "complete": a["complete"],
            "matched": a["match"],
        }
        for name, role in (
            ("plain", "seam_equal"),
            ("ease", "ease"),
            ("gather", "gather"),
        ):
            z[name + "_hits"] = r[role]["three"]
            z[name + "_matched"] = r[role]["match"]
        if k in ("joint", "mode"):
            v = "predicted" if k == "joint" else k
            hist = original["scores"]["joint_" + v]
            if codes != raw["rules"][v] or any(
                z[m] != hist[m] for m in (*FIELDS, "matched", "complete")
            ):
                raise ValueError("Control score changed")
        out[k] = {
            **z,
            "changed": sum(
                c != b for c, b in zip(codes, new["rules"]["silent"], strict=True)
            ),
            "different": int(codes != new["rules"]["silent"]),
        }
    return {
        **{k: original[k] for k in ("group", "unseen", "novel")},
        "available": new["available"],
        "scores": out,
    }


def tables(rows):
    t = {}
    pairs = []
    for g, n in (("all", 500), ("available", 337), ("unseen", 111), ("novel", 42)):
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Cohort drift")
        for k in ARMS:
            t[g, k] = {
                "group": g,
                "arm": k,
                "n": n,
                **{m: sum(r["scores"][k][m] for r in sub) for m in sub[0]["scores"][k]},
            }
            if k != "aligned":
                diff = [
                    [r["scores"]["aligned"][m] - r["scores"][k][m] for m in FIELDS]
                    for r in sub
                ]
                pairs.extend(
                    {"group": g, "control": k, **v}
                    for v in compare.intervals(sub, FIELDS, diff)
                )
    a = t["all", "aligned"]["full_rule"]
    gate = {
        "five": int(
            all(a >= 5 + t["all", k]["full_rule"] for k in ("joint", "silent"))
        ),
        "controls": int(
            all(a > t["all", k]["full_rule"] for k in ("mode", "shift", "shuffled"))
        ),
        "novel": int(
            all(
                t[g, "aligned"]["full_rule"] >= t[g, "joint"]["full_rule"]
                for g in ("unseen", "novel")
            )
        ),
    }
    lower = {
        r["control"]: r["lo"]
        for r in pairs
        if r["metric"] == "full_rule" and r["group"] == "all"
    }
    return {
        "description_command_scores.csv": list(t.values()),
        "description_command_pairs.csv": pairs,
        "description_command_gate.csv": [
            {
                **gate,
                "advance": int(all(gate.values())),
                "clear": int(min(lower[k] for k in ("silent", "shuffled")) > 0),
            }
        ],
    }


def run(root, paired, refs, archive, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    q = read(root / old.STUDY / "protocol.json")
    if (
        cfg["spec"] != digest(pred.SPEC)
        or cfg["code"] != digest(Path(pred.__file__))
        or cfg["paired"] != q["paired"]
        or q["paired"] != digest(paired / "paired.json")
        or q["refs"] != digest(refs)
    ):
        raise ValueError("Inconsistent sources")
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "paired": cfg["paired"],
        "refs": q["refs"],
        "archives": {pred.STUDY: archive, **ARCHIVES},
        "modules": [
            digest(Path(m.__file__)) for m in (pred, old, store, compare, audit)
        ],
        "helpers": signature(
            (
                "score_rule_recovery",
                "score_stitch_program",
                "score_stitch_vertex",
                "grade_stitch_vertex",
                "score_coupled_images",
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
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
