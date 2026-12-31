"""Verify blind command changes and measure separate reference-selected menu coverage."""

import argparse
import json
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import receiver_vector_budget as pred

prior = pred.prior
base = prior.base
store = pred.store
STUDY = "grade_receiver_vector_budget"
ARCHIVES = {
    **pred.previous.ARCHIVES,
    pred.previous.STUDY: "b1055820ac990a6684ad05a3163290174cbf0be54969887083db1dbae674cd94",
    pred.STUDY: "f1bb4b6b202350a7d9729d7424c9f4489a9fd1b6a0b4b2d7e0d23c532c079e08",
}
ARMS = ("median", *pred.ARMS)
GROUPS = {"all": 500, "unseen": 111, "novel": 42, "new": 124, "short": 6}


def expand(m, book):
    bank = []
    for options, subset in zip(m["bank"], book, strict=True):
        entries = []
        for (label, center, _), v in zip(options, subset, strict=True):
            vectors = v["vectors"]
            if vectors[0] != center or not 0 <= v["pick"] < len(vectors) <= 15:
                raise ValueError("Budget drift")
            entries.extend((label, z, 1) for z in vectors)
        bank.append(entries)
    return bank, prior.catalog({**m, "bank": bank})


def capacity(s, tables, p, tgt, old):
    values = old["out"]
    w = {}
    out = {
        "median": values["median"],
        "far": values["compact"],
        "observed": values["observed"],
    }
    for k, (bank, cat) in tables.items():
        value = out["median"]
        if value != out["observed"]:
            level, w[k] = prior.flexible(s, bank, cat, p, tgt)
            if level not in (3, 4):
                raise ValueError("Direction lost")
            value = int(level == 4)
        out[k] = value
    if not all(out["median"] <= out[k] <= out["observed"] for k in pred.ARMS):
        raise ValueError("Non-nested menu")
    return {"capacity": out, "witness": w}


def blind(p, ops, gt, truth, tgt, orig, history):
    out = {}
    for k, commands in {"median": p["operations"], **ops}.items():
        for a, b in zip(p["operations"], commands, strict=True):
            if (a and a[:2]) != (b and b[:2]):
                raise ValueError("Changed type or direction")
        v = {**p, "operations": commands}
        src = prior.support.labels(v)
        stats = {}
        for name, sewn in (("signed", True), ("exact", False)):
            z = prior.match(prior.rings(src, sewn), prior.rings(tgt, sewn))
            old = orig["values"][name]
            if min(3, z) != min(3, old) or (k == "median" and z != old):
                raise ValueError("Order check")
            stats[name] = int(z == 4)
        named = base.grade(v, gt, truth)["named"]
        if k == "median" and named != history["trace"]["named"]:
            raise ValueError("Named baseline")
        out[k] = {"changed": int(commands != p["operations"]), **stats, "named": named}
    return out


def assess(s, menus, books, bank, items, sig, ref):
    _, h, _, q, history, old, observed, trial = items
    name = pred.pred.prior.base.STUDY
    if trial["input"] != {name: sig[name]} or observed["input"] != {
        k: sig[k] for k in pred.previous.ARCHIVES
    }:
        raise ValueError("Mixed case order")
    p = h["plans"]["height"]
    if pred.predict(s, bank, books, p)["operations"] != trial["operations"]:
        raise ValueError("Blind drift")
    gt = base.old.structure(json.loads(ref["geometry_text"]))
    truth = base.expected(*base.reference(ref))
    tgt = prior.annotated(gt, truth=truth)
    new = observed["out"]["new"]
    row = {
        **{k: history[k] for k in ("group", "unseen", "novel")},
        "new": new,
        "blind": blind(p, trial["operations"], gt, truth, tgt, old, history),
        **capacity(s, menus, p, tgt, observed),
    }
    if "short" in observed:
        row["short"] = capacity(s, menus, q["plan"], tgt, observed["short"])
    return row


def decision(cap, actual):
    a = actual["receiver"]
    b = actual["median"]
    return {
        "select": int(cap["receiver"] - cap["median"] >= 126),
        "draw": int(
            a["signed"] >= 5 + b["signed"]
            and a["signed"] > max(actual[x]["signed"] for x in ("fixed", "far"))
            and a["exact"] >= b["exact"]
        ),
    }


def tables(rows, stats):
    bounds = []
    estimates = []
    pairs = []
    training = []
    arrays = []
    for g, methods in stats.items():
        for k, raw in methods.items():
            training.append(
                {
                    "group": g,
                    "arm": k,
                    **dict(
                        zip(
                            ("entries", "occurrences", "median", "chosen", "menu"),
                            raw,
                            strict=True,
                        )
                    ),
                }
            )
    for g, n in GROUPS.items():
        sub = (
            [r["short"] for r in rows if "short" in r]
            if g == "short"
            else [r for r in rows if g == "all" or r[g]]
        )
        if len(sub) != n:
            raise ValueError("Different cohort")
        bounds.append(
            {
                "group": g,
                "n": n,
                **{k: sum(r["capacity"][k] for r in sub) for k in (*ARMS, "observed")},
            }
        )
        if g != "short":
            for k in ARMS:
                estimates.append(
                    {
                        "group": g,
                        "arm": k,
                        "n": n,
                        **{
                            m: sum(r["blind"][k][m] for r in sub)
                            for m in ("changed", "signed", "exact", "named")
                        },
                    }
                )
        for k in ARMS[:-1]:
            for m in (
                ("capacity",)
                if g == "short"
                else ("capacity", "signed", "exact", "named")
            ):

                def score(r, a, m=m):
                    return r[m][a] if m == "capacity" else r["blind"][a][m]

                d = [score(r, "receiver") - score(r, k) for r in sub]
                pairs.append(
                    {
                        "group": g,
                        "control": k,
                        "metric": m,
                        "gain": d.count(1),
                        "loss": d.count(-1),
                    }
                )
                if g == "all":
                    arrays.append(d)
    cis = cluster([r["group"] for r in rows], np.column_stack(arrays))
    intervals = [
        {**row, **{k: v[k] for k in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")}}
        for row, v in zip([r for r in pairs if r["group"] == "all"], cis, strict=True)
    ]
    if bounds[0]["observed"] - bounds[0]["median"] != 140:
        raise ValueError("Wrong reference improvement")
    gate = decision(bounds[0], {r["arm"]: r for r in estimates if r["group"] == "all"})
    return {
        "receiver_budget_" + k + ".csv": v
        for k, v in (
            ("scores", estimates),
            ("capacity", bounds),
            ("training", training),
            ("pairs", pairs),
            ("intervals", intervals),
            ("gate", [gate]),
        )
    }


def run(root, paired, refs, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    file = root / pred.STUDY / "menus.json"
    path = root / "regional_fit/all/done.json"
    if not (
        cfg["code"] == digest(Path(pred.__file__))
        and cfg["spec"] == digest(pred.SPEC)
        and digest(file) == cfg["menus"]
        and cfg["paired"] == digest(paired / "paired.json")
        and digest(path) == cfg["bank"] == pred.BANK
        and digest(refs) == read(root / pred.previous.STUDY / "protocol.json")["refs"]
    ):
        raise ValueError("Changed input")
    data = read(file)
    m = read(path)
    s = pred.pred.decoder(m)
    menus = {k: expand(m, data["books"][k]) for k in ("fixed", "receiver")}
    cases = base.old.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "archives": ARCHIVES,
        "menus": cfg["menus"],
        "paired": cfg["paired"],
        "refs": digest(refs),
        "bank": cfg["bank"],
        "modules": [
            digest(Path(mod.__file__))
            for mod in (pred, prior, pred.previous, base, store)
        ],
        "helpers": signature(
            (
                "typed_capacity",
                "cluster_plan_rules",
                "audit_ordered_instructions",
                "score_coupled_images",
                "grade_typed_links",
                "score_rule_recovery",
                "plan_typed_links",
            )
        ),
    }

    def process(i, items, sig):
        return assess(s, menus, data["books"], m["bank"], items, sig, cases[i - 1])

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        process,
        lambda rows: tables(rows, data["stats"]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
