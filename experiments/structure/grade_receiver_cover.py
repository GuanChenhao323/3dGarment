"""Compare command support at frozen empirical covers and matched allocations."""

import argparse
import json
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_receiver_vector_budget as old
from experiments.structure import receiver_cover as pred

base = old.base
store = old.store
STUDY = "grade_receiver_cover"
DICTIONARY = "a964d12ee189e17ce0519034f33ab4ba7a866b5163a02de41183aa9340105ae7"
ARCHIVES = {
    **old.ARCHIVES,
    old.STUDY: "0b012f725e42a1697a0bc87007ca8a732923001cbad477c6495b342025251078",
}


def expand(m, book):
    bank = []
    for labels, entries in zip(m["bank"], book, strict=True):
        vectors = []
        for (label, median, _), options in zip(labels, entries, strict=True):
            if median != options[0] or len(options) != len(set(map(tuple, options))):
                raise ValueError("Missing median or repeat")
            vectors.extend((label, z, 1) for z in options)
        bank.append(vectors)
    return bank, old.prior.catalog({**m, "bank": bank})


def combine(s, menus, p, target, prev, record):
    values = prev["out"]
    cap = {
        "median": values["median"],
        "far": values["compact"],
        "observed": values["observed"],
    }
    w = {}
    for k, (bank, cat) in menus.items():
        value = cap["median"]
        if value != cap["observed"]:
            level, w[k] = old.prior.flexible(s, bank, cat, p, target)
            if level not in (3, 4):
                raise ValueError("Lost donor assignment")
            value = int(level == 4)
        cap[k] = value
    z = {"capacity": cap, "witness": w}
    if not all(
        z["capacity"][k] == record["capacity"][k] for k in ("median", "far", "observed")
    ):
        raise ValueError("Different comparison")
    z["capacity"].update(record["capacity"])
    if not all(
        z["capacity"]["median"] <= v <= z["capacity"]["observed"]
        for v in z["capacity"].values()
    ):
        raise ValueError("Not nested")
    return z


def assess(s, menus, items, sig, ref):
    _, h, _, q, _, _, obs, _, r = items
    if r["input"] != {k: sig[k] for k in old.ARCHIVES}:
        raise ValueError("Changed source")
    gt = base.old.structure(json.loads(ref["geometry_text"]))
    t = old.prior.annotated(gt, truth=base.expected(*base.reference(ref)))
    row = combine(s, menus, h["plans"]["height"], t, obs, r)
    if "short" in r:
        row["short"] = combine(s, menus, q["plan"], t, obs["short"], r["short"])
    return {**row, **{k: r[k] for k in ("group", "novel", "unseen", "new")}}


def tables(rows, book):
    series = []
    pairs = []
    deltas = []
    for g, n in old.GROUPS.items():
        sub = (
            [r["short"] for r in rows if "short" in r]
            if g == "short"
            else [r for r in rows if g == "all" or r[g]]
        )
        if len(sub) != n:
            raise ValueError("Different population")
        series.append(
            {
                "group": g,
                "n": n,
                **{
                    k: sum(r["capacity"][k] for r in sub)
                    for k in sorted(sub[0]["capacity"])
                },
            }
        )
        for k in ("receiver", "far", "minimum", "matched", "observed"):
            delta = [r["capacity"]["minimax"] - r["capacity"][k] for r in sub]
            pairs.append(
                {
                    "group": g,
                    "control": k,
                    "gain": delta.count(1),
                    "loss": delta.count(-1),
                }
            )
            if g == "all":
                deltas.append(delta)
    ci = cluster([r["group"] for r in rows], np.column_stack(deltas))
    intervals = [
        {**r, **{k: v[k] for k in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")}}
        for r, v in zip(pairs[: len(deltas)], ci, strict=True)
    ]
    training = [{"arm": k, **book["stats"][k]} for k in ("receiver", *pred.METHODS)]
    decision = {
        "select": int(series[0]["minimax"] - series[0]["median"] >= 126),
        **book["summary"],
    }
    return {
        "receiver_cover_" + k + ".csv": v
        for k, v in (
            ("scores", series),
            ("pairs", pairs),
            ("intervals", intervals),
            ("training", training),
            ("gate", [decision]),
        )
    }


def run(root, paired, refs, full, published):
    d = root / pred.STUDY
    cfg = read(d / "protocol.json")
    path = root / "regional_fit/all/done.json"
    if not (
        digest(d / "dictionary.json") == DICTIONARY
        and digest(path) == pred.old.BANK
        and digest(refs) == read(root / old.STUDY / "protocol.json")["refs"]
        and cfg["paired"] == digest(paired / "paired.json")
        and cfg["code"] == digest(Path(pred.__file__))
        and cfg["spec"] == digest(pred.SPEC)
        and cfg["training"] == digest(root / pred.old.STUDY / "protocol.json")
    ):
        raise ValueError("Changed training")
    book = read(d / "dictionary.json")
    m = read(path)
    s = pred.old.pred.decoder(m)
    menus = {k: expand(m, book["books"][k]) for k in pred.METHODS}
    cases = base.old.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "archives": ARCHIVES,
        "dictionary": DICTIONARY,
        "training": digest(d / "protocol.json"),
        "paired": cfg["paired"],
        "refs": digest(refs),
        "modules": [
            digest(Path(mod.__file__)) for mod in (pred, old, old.prior, base, store)
        ],
        "helpers": signature(
            (
                "typed_capacity",
                "cluster_plan_rules",
                "audit_ordered_instructions",
                "score_coupled_images",
                "score_rule_recovery",
                "plan_typed_links",
            )
        ),
    }

    def process(i, items, sig):
        return assess(s, menus, items, sig, cases[i - 1])

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root, STUDY, tag, full, published, process, lambda rows: tables(rows, book)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
