"""Measure the exact support of local alternatives in the S393 neighborhoods."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read
from score_anonymous_beam import shape
from seam_fragments import signature

from experiments.structure import grade_contact_votes as grade
from experiments.structure import source_cover as cover

pred, store, require = grade.pred, grade.store, grade.require
STUDY = "neighbor_closure"
SPEC = Path("docs/neighbor-closure.md")
ARMS = ("near", "shift")
ARCHIVES = {
    pred.STUDY: "fb13c2f04de1fc8ee2ec98c278cad1e6afe62bc024f031122b77e946f9ada67c",
    grade.STUDY: "6a05c0a99eaaf8b930d77265511c783a9f9363a5284bc7a13a1929cf8241614c",
    grade.prior: pred.CONTROL,
}


def stages(search, host, donors, target, base):
    out = {}
    lower = 0
    impossible = False
    for stage in cover.STAGES:
        if base[stage]:
            v = {
                "status": "found",
                "sources": [],
                "picks": (host - search.offsets[:-1]).tolist(),
                "scores": base,
            }
        elif impossible:
            v = {"status": "infeasible"}
        else:
            v = cover.solve(search, host, donors, target, stage)
        if v["status"] == "found":
            n = len(v["sources"])
            require(n >= lower and (n == 0) == bool(base[stage]))
            lower = n
        elif v["status"] == "infeasible":
            impossible = True
        out[stage] = v
    return out


def evaluate(i, items, sig, pop, search, logits, m, counts, near, train):
    vote, score, original = items
    require(
        score["input"][pred.STUDY] == sig[pred.STUDY]
        and vote["input"][grade.prior]
        == score["input"][grade.prior]
        == sig[grade.prior]
        and vote["neighbors"] == counts[near[i - 1]].tolist()
    )
    if not score["novel"]:
        return {"novel": False}
    target = grade.grade.old.structure(json.loads(pop[i - 1]["geometry_text"]))
    plan = original["plans"]["joint"]
    raw, z = logits["joint"]
    pred.dec.check(search, m["bank"], plan, raw[i - 1], z[i - 1])
    base = cover.match(shape(plan["actions"]), target)
    hist = score["results"]["joint"]
    require(
        all(
            base[k] == hist[k if k != "triple" else "right_three"] for k in cover.STAGES
        )
    )
    host = search.offsets[:-1] + plan["picks"]
    out = {
        "novel": True,
        "external_new": score["external_new"],
        "miss": not base["incidence"],
        "absent": not hist["seen_three"],
        "base": base,
    }
    for k, j in (("near", i - 1), ("shift", (i - 1 + 250) % 500)):
        ids = near[j]
        out[k] = {
            "ids": ids.tolist(),
            "levels": stages(search, host, train[ids], target, base),
        }
    return out


def tables(rows):
    results = []
    pairs = []
    for group, n in (("novel", 42), ("external_new", 14), ("miss", 34), ("absent", 13)):
        sub = [r for r in rows if r["novel"] and r[group]]
        require(len(sub) == n)
        for s in cover.STAGES:
            hits = {}
            for k in ARMS:
                level = [r[k]["levels"][s] for r in sub]
                sizes = [len(v["sources"]) for v in level if v["status"] == "found"]
                hits[k] = [v["status"] for v in level]
                results.append(
                    {
                        "group": group,
                        "stage": s,
                        "arm": k,
                        "n": n,
                        "found": len(sizes),
                        "unknown": hits[k].count("unknown"),
                        "infeasible": hits[k].count("infeasible"),
                        "joint": sizes.count(0),
                        "one": sizes.count(1),
                        "two": sizes.count(2),
                        "more": sum(v > 2 for v in sizes),
                        "max_sources": max(sizes, default=0),
                    }
                )
            d = [
                int(x == "found") - int(y == "found")
                for x, y in zip(hits["near"], hits["shift"], strict=True)
                if "unknown" not in (x, y)
            ]
            pairs.append(
                {
                    "group": group,
                    "stage": s,
                    "n": n,
                    "gain": d.count(1),
                    "loss": d.count(-1),
                    "tie": d.count(0),
                    "unresolved": n - len(d),
                }
            )
    return {"neighbor_closure.csv": results, "neighbor_closure_pairs.csv": pairs}


@torch.no_grad()
def run(
    features, data, serial, plain, paired, root, tower, cells, refs, full, published
):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p = read(root / pred.STUDY / "protocol.json")
    g = read(root / grade.STUDY / "protocol.json")
    require(
        p["code"] == digest(Path(pred.__file__))
        and g["code"] == digest(Path(grade.__file__))
        and g["refs"] == digest(refs)
        and g["archives"][pred.STUDY] == ARCHIVES[pred.STUDY]
    )
    m, logits, h = pred.original.load_bank(
        root, features, data, serial, plain, tower, cells, p["fit"]
    )
    require(p["paired"] == h == g["paired"] == digest(paired / "paired.json"))
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in a]
        for k, a in zip(keys, m["vocab"], strict=True)
    ]
    search = pred.dec.Search(keys, vocab)
    counts, near = pred.training(
        features,
        data,
        serial,
        plain,
        paired,
        root,
        tower,
        cells,
        m,
        search,
        pred.matrix(search),
    )
    require(
        p["hashes"] == [hashlib.sha256(a.tobytes()).hexdigest() for a in (counts, near)]
    )
    _, _, cfg = pred.dec.backbone(features, data, serial, plain, "train")
    _, _, y, _ = pred.fit.reg.train_rows(data, paired, cfg, 10000)
    train = y.numpy()
    require(
        np.array_equal(
            counts, np.stack([v[train].sum(1) for v in pred.matrix(search)], axis=1)
        )
    )
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "refs": g["refs"],
        "paired": h,
        "archives": ARCHIVES,
        "training": hashlib.sha256(train.tobytes()).hexdigest(),
        "modules": [
            digest(Path(a.__file__)) for a in (cover, grade, pred, store, pred.dec)
        ],
        "helpers": signature(
            (
                "anonymous_cover",
                "audit_sewn_order",
                "stitch_topology",
                "score_anonymous_beam",
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "boundary_bundles",
            )
        ),
    }
    pop = store.old.cohort(paired, refs)
    arc = {k: store.old.bind(root / k, v) for k, v in ARCHIVES.items()}
    pilot = {}

    def process(i, items, sig):
        v = evaluate(i, items, sig, pop, search, logits, m, counts, near, train)
        if v["novel"]:
            key = str(i)
            stamp = hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
            if key in pilot:
                require(pilot[key] == stamp)
            elif len(pilot) < 8:
                pilot[key] = stamp
        return v

    for i in range(1, 501):
        if store.old.checked(root / grade.STUDY, arc[grade.STUDY], i)["novel"]:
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
