"""Select local alternatives with bounded evidence on a fixed feasible menu."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import predict_contact_votes as votes
from experiments.structure import supplied_connectivity as solver

SPEC = Path("docs/local-option-lift.md")
STUDY = "local_option_lift"
ARMS = ("shift", "local")
CONTROL = votes.CONTROL
VOTE = "fb13c2f04de1fc8ee2ec98c278cad1e6afe62bc024f031122b77e946f9ada67c"
original, store, dec, fit, require = (
    votes.original,
    votes.store,
    votes.dec,
    votes.fit,
    votes.require,
)


def frequencies(s, train):
    counts = np.bincount(train.ravel(), minlength=len(s.ind))
    require(np.all(np.add.reduceat(counts, s.offsets[:-1]) == len(train)))
    return (counts + 0.5) / (len(train) + np.diff(s.offsets)[s.groups] / 2)


def evidence(s, p, donors):
    q = np.bincount(donors.ravel(), minlength=len(s.ind)) / len(donors)
    return np.log(np.minimum(2.0, 0.5 + 0.5 * q / p))


def prepare(features, data, serial, plain, paired, root, tower, cells):
    cfg = read(root / votes.STUDY / "protocol.json")
    require(
        cfg["code"] == digest(Path(votes.__file__))
        and cfg["archives"] == {original.STUDY: CONTROL}
    )
    m, old, h = original.load_bank(
        root, features, data, serial, plain, tower, cells, cfg["fit"]
    )
    require(cfg["paired"] == h == digest(paired / "paired.json"))
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in a]
        for k, a in zip(keys, m["vocab"], strict=True)
    ]
    s = dec.Search(keys, vocab)
    matrix = votes.matrix(s)
    counts, near = votes.training(
        features, data, serial, plain, paired, root, tower, cells, m, s, matrix
    )
    require(
        cfg["hashes"]
        == [hashlib.sha256(a.tobytes()).hexdigest() for a in (counts, near)]
    )
    _, _, c = dec.backbone(features, data, serial, plain, "train")
    _, _, y, _ = fit.reg.train_rows(data, paired, c, 10000)
    train = y.numpy()
    require(np.array_equal(counts, np.stack([v[train].sum(1) for v in matrix], axis=1)))
    allowed = set(map(tuple, cfg["support"]))
    train_set = set(map(bytes, np.ascontiguousarray(train, dtype=np.int64)))
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": h,
        "fit": cfg["fit"],
        "training": hashlib.sha256(train.tobytes()).hexdigest(),
        "archives": {original.STUDY: CONTROL, votes.STUDY: VOTE},
        "modules": [
            digest(Path(a.__file__))
            for a in (votes, dec, solver, store, fit.reg, original)
        ],
    }
    return (
        tag,
        s,
        m["bank"],
        old["joint"],
        train,
        near,
        frequencies(s, train),
        matrix,
        allowed,
        train_set,
    )


def menu(s, base, donors):
    valid = np.zeros(len(s.ind), dtype=bool)
    valid[base] = True
    valid[donors] = True
    return valid


def mixing(ids, base, donors):
    changed = ids != base
    if not changed.any():
        return 0
    match = donors[:, changed] == ids[changed]
    require(match.any(axis=0).all())
    return 1 if match.all(axis=1).any() else 2


def infer(s, bank, raw, z, plan, donors, shifted, p, matrix, support, seen):
    z = z.astype(float)
    dec.check(s, bank, plan, raw, z)
    starts = s.offsets[:-1]
    base = starts + plan["picks"]
    valid = menu(s, base, donors)
    out, stats = {}, {}
    for name, rows in zip(ARMS, (shifted, donors), strict=True):
        w = z + evidence(s, p, rows)
        v = solver.solve(s, w, valid, [])
        if "actions" not in v:
            require(v["failure"] == "node_limit")
            out[name] = v
            stats[name] = {"failure": v["failure"]}
            continue
        ids = starts + v["picks"]
        gain = float(w[ids].sum() - w[base].sum())
        require(gain >= -1e-4 and valid[ids].all())
        if gain <= 1e-4:
            ids = base
            gain = 0.0
            v = {**plan, "regret": round(float(s.costs(w)[0][base].sum()), 7)}
        else:
            v = dec.attach(s, v, bank, raw)
        dec.check(s, bank, v, raw, w)
        cost = float(z[base].sum() - z[ids].sum())
        require(cost >= -1e-4)
        out[name] = v
        stats[name] = {
            "gain": gain,
            "cost": cost,
            "sources": mixing(ids, base, donors),
            "unseen_totals": int(tuple(matrix[:, ids].sum(1)) not in support),
            "unseen_layout": int(bytes(ids.astype(np.int64)) not in seen),
        }
    return {"plans": out, "evidence": stats}


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tag, s, bank, (raw, z), train, near, p, matrix, support, seen = prepare(
        features, data, serial, plain, paired, root, tower, cells
    )

    def process(i, items, sig):
        original_row, old = items
        require(old["input"][original.STUDY] == sig[original.STUDY])
        j = i - 1
        donors = train[near[j]]
        require(
            np.stack([r[donors].sum(1) for r in matrix], axis=1).tolist()
            == old["neighbors"]
        )
        return infer(
            s,
            bank,
            raw[j],
            z[j],
            original_row["plans"]["joint"],
            donors,
            train[near[(j + 250) % 500]],
            p,
            matrix,
            support,
            seen,
        )

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in fit.height.ARGS:
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
