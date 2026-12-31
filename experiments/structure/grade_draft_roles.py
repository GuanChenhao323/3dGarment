"""Measure complete roles, donors and amounts at independently matched cyclic boundaries."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import predict_draft_roles as pred
from experiments.structure import rank_command_capacity as prior

store = pred.store
base = prior.base
STUDY = "grade_draft_roles"
ARCHIVES = {
    **pred.archive.INPUTS,
    prior.prior.STUDY: "00d39f80d1c2cd3e92ed6349622351e68c73c95769bfe25b8b860c243a6d6138",
    prior.STUDY: "15eadcf57c6f3a13d9c47bcb93ad2d954967e76c10c7cd1ee5b8d9e0ce27ecbb",
    pred.STUDY: "06282ec95bef931a8baa18896867cc4443b24201cbb8930502b73f5e3be10a77",
}
FIELDS = ("type", "donor", "program", "exact_type", "exact_donor", "exact_program")
ARMS = pred.ARMS
GROUPS = {"all": 500, "unseen": 111, "novel": 42, "novel_signed": 6}


def assess(items, sig, ref):
    h, _, histories, previous, v = items
    if (
        histories["input"]["height_draw"] != sig["height_draw"]
        or v["input"] != {k: sig[k] for k in pred.archive.INPUTS}
        or previous["input"]["height_draw"] != sig["height_draw"]
    ):
        raise ValueError("Wrong case")
    p = h["plans"]["height"]
    gt = base.old.structure(json.loads(ref["geometry_text"]))
    truth = base.expected(*base.reference(ref))
    tgt = prior.annotated(gt, truth=truth)
    targets = [prior.rings(tgt, t) for t in (True, False)]
    hist = previous["values"]
    scores = {}
    if "failure" in v:
        raise ValueError("Unexpected missing archived drawing")
    if set(v["commands"]) != set(ARMS) or v["commands"]["height"] != p["operations"]:
        raise ValueError("Wrong proposal")
    for k in ARMS:
        ops = v["commands"][k]
        src = prior.annotated(prior.support.named(p), ops=ops)
        a, b = [
            prior.match(prior.rings(src, t), u)
            for t, u in zip((True, False), targets, strict=True)
        ]
        if not (
            a >= b
            and bool(a) == bool(hist["signed"])
            and bool(b) == bool(hist["exact"])
        ):
            raise ValueError("Boundary drift")
        if k == "height" and [a, b] != [hist["signed"], hist["exact"]]:
            raise ValueError("Height drift")
        if k.startswith("fused_") and (
            a > hist["signed_menu"] or b > hist["exact_menu"]
        ):
            raise ValueError("Outside original choices")
        types = Counter(x[0] if x else "seam_equal" for x in ops)
        mismatch = types != Counter(x[0] for x in truth.values())
        if a >= 2 and mismatch:
            raise ValueError("Impossible types")
        scores[k] = {
            "changed": int(ops != p["operations"]),
            "role_changed": int(
                any(
                    (x and x[:2]) != (y and y[:2])
                    for x, y in zip(ops, p["operations"], strict=True)
                )
            ),
            "different_counts": int(a > 0 and mismatch),
            "wrong_locations": int(a == 1 and not mismatch),
            **dict(
                zip(
                    FIELDS,
                    (int(z >= t) for z in (a, b) for t in (2, 3, 4)),
                    strict=True,
                )
            ),
        }
    return {
        "scores": scores,
        "group": histories["group"],
        "unseen": previous["unseen"],
        "novel": previous["novel"],
        "novel_signed": bool(previous["novel"] and hist["signed"]),
        "signed": int(bool(hist["signed"])),
        "exact": int(bool(hist["exact"])),
    }


def decision(s, prefix):
    b = s["height"]
    a = s[prefix + "graph"]
    ok = (
        a["donor"] >= b["donor"] + 5
        and a["donor"] > max(s[prefix + k]["donor"] for k in ("proxy", "pair"))
        and a["program"] >= b["program"]
    )
    return int(ok)


def tables(rows):
    scores = []
    pairs = []
    data = []
    for g, n in GROUPS.items():
        subset = [r for r in rows if g == "all" or r[g]]
        if len(subset) != n:
            raise ValueError("Wrong support")
        for k in ARMS:
            scores.append(
                {
                    "group": g,
                    "arm": k,
                    "n": n,
                    "signed": sum(r["signed"] for r in subset),
                    "exact": sum(r["exact"] for r in subset),
                    **{
                        m: sum(r["scores"][k][m] for r in subset)
                        for m in subset[0]["scores"][k]
                    },
                }
            )
        for prefix in ("fused_", ""):
            method = prefix + "graph"
            for ctrl in ("height", prefix + "proxy", prefix + "pair", "length"):
                for m in FIELDS:
                    d = [r["scores"][method][m] - r["scores"][ctrl][m] for r in subset]
                    pairs.append(
                        {
                            "group": g,
                            "method": method,
                            "control": ctrl,
                            "metric": m,
                            "gain": d.count(1),
                            "loss": d.count(-1),
                        }
                    )
                    if g == "all":
                        data.append(d)
    ci = cluster([r["group"] for r in rows], np.column_stack(data))
    intervals = [
        {**r, **{k: v[k] for k in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")}}
        for r, v in zip(pairs[: len(data)], ci, strict=True)
    ]
    if any(v["groups"] != 325 for v in intervals):
        raise ValueError("Different clusters")
    s = {z["arm"]: z for z in scores if z["group"] == "all"}
    gate = {"fused": decision(s, "fused_"), "standalone": decision(s, "")}
    return {
        "draft_roles_" + k + ".csv": v
        for k, v in (
            ("scores", scores),
            ("pairs", pairs),
            ("intervals", intervals),
            ("gate", [gate]),
        )
    }


def run(root, paired, refs, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    if not (
        cfg["paired"] == digest(paired / "paired.json")
        and cfg["code"] == digest(Path(pred.__file__))
        and cfg["spec"] == digest(pred.src.SPEC)
        and read(root / prior.STUDY / "protocol.json")["refs"] == digest(refs)
    ):
        raise ValueError("Source drift")
    cases = base.old.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "archives": ARCHIVES,
        "paired": cfg["paired"],
        "refs": digest(refs),
        "modules": [digest(Path(mod.__file__)) for mod in (pred, prior, base, store)],
        "helpers": signature(
            (
                "cluster_plan_rules",
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "score_coupled_images",
                "score_rule_recovery",
            )
        ),
    }

    def process(i, items, sig):
        return assess(items, sig, cases[i - 1])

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
