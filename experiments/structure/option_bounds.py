"""Optimize anonymous graph score deficits on sealed local menus."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read
from score_anonymous_beam import shape

from experiments.structure import anonymous_cost as cost
from experiments.structure import grade_option_lift as grade

pred, store, require, closure = grade.pred, grade.store, grade.require, grade.closure
SPEC = Path("docs/local-option-bounds.md")
STUDY = "local_option_bounds"
ARCHIVES = {
    pred.original.STUDY: pred.CONTROL,
    pred.STUDY: "f575d8b05af4b2713e7284ec6d4997bf7e35b58f097ed9c7f6fa2284bbd8fea3",
    grade.STUDY: "360d09d9157c1974c9f65c00b0f41a3ddcb6f4e9a7a06998cf0223a34e4d54dc",
    closure.STUDY: grade.COVER,
}
ARMS = ("joint", *pred.ARMS, "selective", "bounded")
TOL = 100


def envelopes(groups, base, lift):
    old = base[groups]
    changed = np.arange(len(groups)) != old
    if not np.all(np.abs(lift) <= np.log(2) + 1e-9):
        raise ValueError("Term outside interval")
    return {
        "selective": changed * (np.maximum(0, lift) - np.minimum(0, lift[old])),
        "bounded": changed * (2 * np.log(2)),
    }


def solve(s, z, target, keep, ids):
    costs = s.costs(z)[0]
    r = cost.solve(s, target, costs, keep, True)
    if r["status"] != "optimal":
        require(r["status"] == "unknown")
        return r
    other = s.offsets[:-1] + r["picks"]
    require(np.isin(other, keep).all())
    diff = float(z[ids].sum() - z[other].sum())
    require(abs(diff - (r["cost"] - costs[ids].sum())) < 1e-5)
    return {
        "gap": round(diff * 1e6),
        "picks": r["picks"],
        "changes": int((ids != other).sum()),
    }


def evaluate(i, items, sig, pop, s, bank, logits, train, near, p):
    old, draw, results, menu = items
    require(
        results["input"][pred.STUDY] == sig[pred.STUDY]
        and results["input"][closure.STUDY] == sig[closure.STUDY]
        and draw["input"][pred.original.STUDY] == sig[pred.original.STUDY]
        and results["novel"] == menu["novel"]
    )
    if not menu["novel"] or menu["near"]["levels"]["incidence"]["status"] != "found":
        return {"eligible": False}
    j = i - 1
    target = grade.grade.old.structure(json.loads(pop[j]["geometry_text"]))
    raw, z = logits[0][j], logits[1][j].astype(float)
    base = old["plans"]["joint"]
    starts = s.offsets[:-1]
    first = starts + base["picks"]
    require(menu["near"]["ids"] == near[j].tolist())
    neighbors = train[near[j]]
    keep = np.flatnonzero(pred.menu(s, first, neighbors))
    local = pred.evidence(s, p, neighbors)
    shift = pred.evidence(s, p, train[near[(j + 250) % 500]])
    scores = {
        "joint": z,
        "local": z + local,
        "shift": z + shift,
        **{k: z + a for k, a in envelopes(s.groups, first, local).items()},
    }
    out = {}
    gaps = {}
    for k in ARMS:
        w = scores[k]
        v = draw["plans"][k] if k in pred.ARMS else base
        idx = starts + v["picks"]
        require(np.isin(idx, keep).all())
        real = k in grade.ARMS
        if real:
            pred.dec.check(s, bank, v, raw, w)
            hit = closure.cover.match(shape(v["actions"]), target)["incidence"]
            require(hit == results["results"][k]["incidence"])
            # Replay the best free score within this menu before imposing the target.
            best = pred.solver.solve(s, w, np.isin(s.ind, keep), [])
            require("actions" in best)
            best_ids = starts + best["picks"]
            require(abs(float(w[best_ids].sum() - w[idx].sum())) <= 1.01e-4)
        r = solve(s, w, target, keep, idx)
        if "gap" in r:
            gaps[k] = r["gap"]
            if real:
                require(r["gap"] >= -TOL and (not hit or abs(r["gap"]) <= TOL))
            else:
                require(np.array_equal(w[first], z[first]))
        out[k] = r
    if len(gaps) == len(ARMS):
        require(
            gaps["bounded"] <= gaps["selective"] + TOL
            and gaps["selective"] <= min(gaps["local"], gaps["joint"]) + TOL
        )
    return {"eligible": True, "hit": bool(menu["base"]["incidence"]), "gaps": out}


def tables(rows):
    table = []
    paired = []
    for g, n in (("all", 21), ("hit", 8), ("miss", 13)):
        sub = [
            r["gaps"]
            for r in rows
            if r["eligible"] and (g == "all" or r["hit"] == (g == "hit"))
        ]
        require(len(sub) == n)
        for k in ARMS:
            gaps = [r[k]["gap"] for r in sub if "gap" in r[k]]
            table.append(
                {
                    "group": g,
                    "arm": k,
                    "n": n,
                    "unknown": n - len(gaps),
                    "deficit": sum(q > TOL for q in gaps),
                    "tie": sum(abs(q) <= TOL for q in gaps),
                    "ahead": sum(q < -TOL for q in gaps),
                    "median_micro": round(float(np.median(gaps))) if gaps else 0,
                }
            )
        for ctl in ("joint", "shift"):
            d = [
                v[ctl]["gap"] - v["local"]["gap"]
                for v in sub
                if "gap" in v[ctl] and "gap" in v["local"]
            ]
            paired.append(
                {
                    "group": g,
                    "control": ctl,
                    "n": n,
                    "unknown": n - len(d),
                    "smaller": sum(x > TOL for x in d),
                    "larger": sum(x < -TOL for x in d),
                    "tie": sum(abs(x) <= TOL for x in d),
                }
            )
    return {"option_bounds.csv": table, "option_bounds_pairs.csv": paired}


@torch.no_grad()
def run(
    features, data, serial, plain, paired, root, tower, cells, refs, full, published
):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta, s, bank, logits, train, near, p, *_ = pred.prepare(
        features, data, serial, plain, paired, root, tower, cells
    )
    cfg = read(root / grade.STUDY / "protocol.json")
    require(
        meta == read(root / pred.STUDY / "protocol.json")
        and cfg["code"] == digest(Path(grade.__file__))
        and cfg["refs"] == digest(refs)
        and cfg["paired"] == meta["paired"]
    )
    tag = {
        "archives": ARCHIVES,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": meta["paired"],
        "refs": cfg["refs"],
        "modules": [
            digest(Path(mod.__file__))
            for mod in (pred, grade, closure, cost, cost.flow, store)
        ],
    }
    pop = store.old.cohort(paired, refs)
    arc = {k: store.old.bind(root / k, v) for k, v in ARCHIVES.items()}
    pilot = {}

    def process(i, items, sig):
        v = evaluate(i, items, sig, pop, s, bank, logits, train, near, p)
        if v["eligible"]:
            key = str(i)
            stamp = hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
            if key in pilot:
                require(pilot[key] == stamp)
            elif len(pilot) < 8:
                pilot[key] = stamp
        return v

    for i in range(1, 501):
        t = store.old.checked(root / closure.STUDY, arc[closure.STUDY], i)
        if t["novel"] and t["near"]["levels"]["incidence"]["status"] == "found":
            process(
                i,
                [store.old.checked(root / k, v, i) for k, v in arc.items()],
                {k: v[f"case_{i:03d}.json"] for k, v in arc.items()},
            )
            if len(pilot) == 8:
                break
    require(len(pilot) == 8)
    tag["pilot"] = pilot
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (*pred.fit.height.ARGS, "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
