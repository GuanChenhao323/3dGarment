"""Re-solve the target and training-bank assignments on substituted images."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import observed_graph_rivals as old

pred = old.pred
store = old.store
fixed = old.fixed
require = old.require
grade = old.grade
ARMS = old.ARMS
SPEC = Path("docs/image-rival-margin.md")
STUDY = "image_rival_margin"
RECEIPT = "9a734e4e2e7e08245ad06c0d1fe9054729c5b881d626d30443e0690d5c12ae2e"
VIEWS = ("self", "near", "rotate")
TOL = 100


def neighbors(x):
    x = x.double()
    norm = x.norm(dim=1, keepdim=True)
    require(len(x) > 1 and torch.isfinite(norm).all() and norm.min() > 0)
    v = x / norm
    sim = v @ v.T
    sim.fill_diagonal_(-torch.inf)
    return sim.argmax(1).tolist()


def solve(search, allowed, z, bank):
    v = fixed.solve(search, z, allowed, [])
    if "actions" not in v:
        return {"failure": v["failure"]}
    ids = search.offsets[:-1] + v["picks"]
    require(allowed[ids].all())
    x = np.asarray(z, dtype=np.float64)
    scores = x[bank.plans].sum(1)
    best = int(scores.argmax())
    a = round(1e6 * x[ids].sum())
    b = round(1e6 * scores[best])
    return {"target": a, "rival": b, "margin": a - b, "best": best, "picks": v["picks"]}


def evaluate(i, items, sig, pop, reg, search, logits, bank, near):
    row, history = items
    require(
        row["input"][grade.STUDY] == sig[grade.STUDY]
        and row["novel"] == history["novel"]
    )
    if not row["novel"]:
        return {"novel": False}
    require(row["external_new"] == history["external_new"])

    def data(j):
        return grade.grade.old.structure(json.loads(pop[j]["geometry_text"]))

    target = data(i - 1)
    allowed = fixed.restrict(
        search, set(target[0]), fixed.counts(target, "graph"), "graph"
    )
    require(not isinstance(allowed, str))
    ranks = {"self": i - 1, "near": near[i - 1], "rotate": (i - 1 + 250) % 500}
    require(ranks["near"] != i - 1)
    ids = {k: reg.keys(data(j))[4] for k, j in ranks.items()}
    scores = {}
    for arm in ARMS:
        oldrow = row["scores"][arm]
        require("failure" not in oldrow)
        archive = oldrow["summary"]
        out = {
            k: solve(search, allowed, logits[arm][1][j], bank) for k, j in ranks.items()
        }
        orig = out["self"]
        require(
            "failure" not in orig
            and abs(orig["target"] - archive["target"]) <= TOL
            and orig["rival"] == archive["rival"]
            and orig["best"] == archive["best"]
        )
        scores[arm] = {
            "views": out,
            "miss": 1 - oldrow["auto"]["incidence"],
            "decisive": int(archive["decision"] == "seen_decisive"),
        }
    return {
        "novel": True,
        "external_new": row["external_new"],
        "same": {k: int(v == ids["self"]) for k, v in ids.items()},
        "substitutes": {k: v + 1 for k, v in ranks.items()},
        "scores": scores,
    }


def summary(rows, arm, k, group):
    valid = [r for r in rows if "failure" not in r["scores"][arm]["views"][k]]
    a = [r["scores"][arm]["views"]["self"]["margin"] for r in valid]
    b = [r["scores"][arm]["views"][k]["margin"] for r in valid]
    diff = [x - y for x, y in zip(a, b, strict=True)]
    higher = sum(v > TOL for v in diff)
    lower = sum(v < -TOL for v in diff)
    return {
        "group": group,
        "arm": arm,
        "view": k,
        "n": len(rows),
        "failed": len(rows) - len(valid),
        "distinct": len({r["substitutes"][k] for r in rows}),
        "same_graph": sum(r["same"][k] for r in rows),
        "actual_win": sum(x > TOL for x in a),
        "sub_win": sum(x > TOL for x in b),
        "higher": higher,
        "lower": lower,
        "tie": len(diff) - higher - lower,
        "median_micro": round(float(np.median(diff))) if diff else 0,
        "mean_micro": round(float(np.mean(diff))) if diff else 0,
    }


def tables(rows):
    sub = [r for r in rows if r["novel"]]
    ext = [r for r in sub if r["external_new"]]
    require(len(rows) == 500 and len(sub) == 42 and len(ext) == 14)
    result = []
    for arm in ARMS:
        for g, seq in [
            ("novel", sub),
            ("external_new", ext),
            ("miss", [r for r in sub if r["scores"][arm]["miss"]]),
            (
                "seen_decisive",
                [
                    r
                    for r in sub
                    if r["scores"][arm]["miss"] and r["scores"][arm]["decisive"]
                ],
            ),
        ]:
            result.extend(summary(seq, arm, k, g) for k in VIEWS[1:])
    return {"image_rival_margin.csv": result}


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
    folder = root / "regional_fit/all"
    state = {
        k: np.load(folder / (k + ".npy"), allow_pickle=False) for k in ("mean", "std")
    }
    x, _ = pred.fit.reg.visual(features, tower, cells, "val", 500, state)
    near = neighbors(x)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "refs": src["refs"],
        "paired": h,
        "fit": trained,
        "archives": {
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
    arc = {k: store.old.bind(root / k, v) for k, v in tag["archives"].items()}
    pilot = {}

    def process(i, items, sig):
        v = evaluate(i, items, sig, pop, reg, search, logits, check.bank, near)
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
