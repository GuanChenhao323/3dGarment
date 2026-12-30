"""Probe how much structural evidence remains after fixing panel and stitch totals."""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import vstack

from experiments.structure import image_rival_margin as image
from experiments.structure import observed_graph_rivals as old

pred = old.pred
store = old.store
fixed = old.fixed
require = old.require
grade = old.grade
MARGIN = "a5f5eac7a4986aa99102c40031a01e23ef426b0ddd3592378ac5d5ecbce30cbd"
SPEC = Path("docs/fixed-two-totals.md")
STUDY = "fixed_two_totals"
RECEIPT = "9a734e4e2e7e08245ad06c0d1fe9054729c5b881d626d30443e0690d5c12ae2e"
VIEWS = ("self", "near", "rotate")
TOL = 100


FIELDS = (*fixed.levels.FIELDS, "kind", "donor", "full")


def constraints(search):
    return np.stack(
        [search.classes * search.is_panel, search.classes * ~search.is_panel]
    ).astype(float)


def solve(search, z, rows, totals, original):
    if "actions" in original:
        ids = search.offsets[:-1] + original["picks"]
        if np.array_equal(rows[:, ids].sum(1), totals):
            return original, 1
    fine, broad = search.costs(z)
    mat = vstack([search.A, rows], format="csc")
    lo = np.r_[search.lo, totals]
    hi = np.r_[search.hi, totals]
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        opt = milp(
            fine,
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(mat, lo, hi),
            options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
        )
    if not opt.success:
        if opt.status not in (1, 2):
            raise ValueError(opt.message)
        return {"failure": "node_limit" if opt.status == 1 else "infeasible"}, 0
    ids = np.flatnonzero(np.rint(opt.x))
    layout = search.unpack(ids, fine, broad)
    require(
        abs(layout["fine"] - opt.fun) <= 1e-5
        and np.array_equal(rows[:, ids].sum(1), totals)
    )
    return {
        "picks": layout["picks"],
        "actions": layout["actions"],
        "regret": round(layout["fine"], 7),
        "mismatch": 0,
    }, 0


def evaluate(i, items, sig, pop, reg, search, m, logits, roster, lookup):
    observed, history, results = items
    require(
        observed["input"][old.STUDY] == sig[old.STUDY]
        and observed["input"][grade.STUDY] == sig[grade.STUDY]
        and observed["novel"] == results["novel"]
    )
    if not results["novel"]:
        return {"novel": False}
    target = grade.grade.old.structure(json.loads(pop[i - 1]["geometry_text"]))
    keys = reg.keys(target)
    truth = grade.grade.expected(*grade.grade.reference(pop[i - 1]))
    desired = grade.ordered.counts(v[0] for v in truth.values())
    gt = grade.annotated(target, truth=truth)
    rings = {k: grade.rings(gt, k == "sewn") for k in ("sewn", "exact")}
    totals = np.array([len(target[0]), len(target[1])])
    rows = constraints(search)
    out = {}
    base = results["results"]["joint"]
    sup = history["scores"]["joint"]
    require(sup["auto"]["oriented"] == base["oriented"])
    for k in VIEWS:
        rank = observed["substitutes"][k]
        require((rank == i) == (k == "self"))
        bound = observed["scores"]["joint"]["views"][k]
        raw, z = [a[rank - 1] for a in logits["joint"]]
        z = z.astype(float)
        orig = lookup(rank)
        pred.dec.check(search, m["bank"], orig, raw, z)
        v, reused = solve(search, z, rows, totals, orig)
        stats = dict.fromkeys(FIELDS, 0)
        deficit = None
        if "actions" in v:
            if not reused:
                v = pred.dec.attach(search, v, m["bank"], raw)
            pred.dec.check(search, m["bank"], v, raw, z)
            data = fixed.levels.named(v)
            require([len(data[0]), len(data[1])] == totals.tolist())
            stats.update(fixed.levels.compare(reg.keys(data), keys))
            stats.update(old.measure(v, reg, keys, desired, rings))
            if reused and k == "self":
                require(all(stats[t] == base[t] for t in FIELDS))
            ids = search.offsets[:-1] + v["picks"]
            deficit = round(1e6 * z[ids].sum()) - bound["target"]
            require(deficit >= -TOL)
            if "actions" in orig:
                require(v["regret"] >= orig["regret"] - 1e-4)
        out[k] = {
            "plan": v,
            "stats": stats,
            "reuse": reused,
            "gap": deficit,
            "rank": rank,
        }
    return {
        "novel": True,
        "external_new": observed["external_new"],
        "seen": tuple(totals) in roster,
        "plans": out,
        "auto": {t: base[t] for t in FIELDS},
        "named": sup["forced"],
    }


def tables(rows):
    result = []
    changes = []
    for g, n in (("novel", 42), ("external_new", 14), ("seen", None), ("absent", None)):
        sub = [
            r
            for r in rows
            if r["novel"]
            and (r["seen"] == (g == "seen") if g in ("seen", "absent") else r[g])
        ]
        if n is not None:
            require(len(sub) == n)
        for k in VIEWS:
            plans = [r["plans"][k] for r in sub]
            gaps = [v["gap"] for v in plans if v["gap"] is not None]
            result.append(
                {
                    "group": g,
                    "arm": k,
                    "n": len(sub),
                    "failed": len(plans) - len(gaps),
                    "reuse": sum(v["reuse"] for v in plans),
                    **{t: sum(v["stats"][t] for v in plans) for t in FIELDS},
                    "positive": sum(x > TOL for x in gaps),
                    "median_micro": round(float(np.median(gaps))) if gaps else 0,
                }
            )
        for k in ("auto", "near", "rotate", "named"):
            for t in ("incidence", "oriented"):
                diff = [
                    r["plans"]["self"]["stats"][t]
                    - (r[k] if k in ("auto", "named") else r["plans"][k]["stats"])[t]
                    for r in sub
                ]
                changes.append(
                    {
                        "group": g,
                        "control": k,
                        "metric": t,
                        "n": len(sub),
                        "higher": diff.count(1),
                        "lower": diff.count(-1),
                        "tie": diff.count(0),
                    }
                )
            if k in ("near", "rotate"):
                d = [
                    r["plans"][k]["gap"] - r["plans"]["self"]["gap"]
                    for r in sub
                    if all(r["plans"][v]["gap"] is not None for v in (k, "self"))
                ]
                changes.append(
                    {
                        "group": g,
                        "control": k,
                        "metric": "smaller_gap",
                        "n": len(d),
                        "higher": sum(x > TOL for x in d),
                        "lower": sum(x < -TOL for x in d),
                        "tie": sum(abs(x) <= TOL for x in d),
                    }
                )
    return {"two_totals_scores.csv": result, "two_totals_pairs.csv": changes}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    root,
    tower,
    cells,
    trained,
    paired,
    refs,
    receipt,
    full,
    published,
):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m, logits, h = pred.load_bank(
        root, features, data, serial, plain, tower, cells, trained
    )
    src = read(root / old.STUDY / "protocol.json")
    cfg = read(root / pred.STUDY / "protocol.json")
    before = read(root / fixed.STUDY / "protocol.json")
    require(
        src["code"] == digest(Path(old.__file__))
        and src["refs"] == before["refs"] == digest(refs)
        and src["paired"] == before["paired"] == h == digest(paired / "paired.json")
        and cfg["fit"] == trained
        and cfg["code"] == digest(Path(pred.__file__))
        and before["code"] == digest(Path(fixed.__file__))
    )
    require(src["archives"][grade.STUDY] == receipt and src["fit"] == trained)
    check_margin = read(root / image.STUDY / "protocol.json")
    require(
        check_margin["code"] == digest(Path(image.__file__))
        and check_margin["archives"][grade.STUDY] == receipt
    )
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "refs": src["refs"],
        "paired": h,
        "fit": trained,
        "archives": {
            image.STUDY: MARGIN,
            old.STUDY: RECEIPT,
            grade.STUDY: receipt,
        },
        "modules": [
            digest(Path(k.__file__))
            for k in (
                grade,
                pred,
                store,
                pred.fit.loss,
                fixed,
                fixed.levels,
                grade.ordered,
                pred.dec,
            )
        ],
    }
    pop = store.old.cohort(paired, refs)
    reg = fixed.levels.Registry()
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    search = pred.dec.Search(keys, vocab)
    _, _, train = pred.dec.backbone(features, data, serial, plain, "train")
    tk, tv, y, _ = pred.fit.reg.train_rows(data, paired, train, 10000)
    require(pred.fit.reg.compact([tk, tv]) == pred.fit.reg.compact([keys, vocab]))
    check = old.Rivals(search, y)
    roster = set(
        map(tuple, constraints(search)[:, check.bank.plans].sum(2).T.astype(int))
    )
    original = store.old.bind(root / grade.prior, pred.CONTROL)

    def lookup(j):
        return store.old.checked(root / grade.prior, original, j)["plans"]["joint"]

    arc = {k: store.old.bind(root / k, v) for k, v in tag["archives"].items()}
    pilot = {}

    def process(i, items, sig):
        v = evaluate(i, items, sig, pop, reg, search, m, logits, roster, lookup)
        if str(i) in pilot:
            require(checksum(v) == pilot[str(i)])
        return v

    def checksum(v):
        return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()

    for i in range(1, 501):
        r = store.old.checked(root / grade.STUDY, arc[grade.STUDY], i)
        if r["novel"]:
            sig = {k: v[f"case_{i:03d}.json"] for k, v in arc.items()}
            items = [store.old.checked(root / k, v, i) for k, v in arc.items()]
            pilot[str(i)] = checksum(process(i, items, sig))
            if len(pilot) == 8:
                break
    require(len(pilot) == 8)
    tag["pilot"] = pilot
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in pred.fit.height.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    p.add_argument("trained")
    for k in ("paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
