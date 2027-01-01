"""Diagnostic only. Require reference panel names and progressively disclose mirror information."""

import argparse
import json
from copy import copy
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read
from scipy.sparse import csc_matrix, vstack

from experiments.structure import reflection_decoder as prev

SPEC = Path("docs/reflection-information.md")
STUDY = "reflection_information"
ARMS = ("roster", "shared", "count", "coupled")
src = prev.src
dec = prev.dec
store = prev.store


def disclose(ref, rules):
    n = {p["name"]: len(p["edges"]) for p in json.loads(ref["geometry_text"])["panels"]}
    names = src.prior.fit.pairs(ref)
    return tuple(
        (a, b, k) for a, b, k in rules if (a, b) in names and n[a] == k == n[b]
    )


def messages(rules, truth):
    names = {t[:2] for t in truth}
    return {
        "roster": tuple(sorted({x for a, b in names for x in (a, b)})),
        "shared": tuple(t for t in rules if t[:2] in names),
        "count": truth,
        "coupled": truth,
    }


def satisfied(geometry, mode, info):
    sizes, pairs = geometry
    if mode == "roster":
        return all(p in sizes for p in info)
    selected = [
        j for j, (a, b, n) in enumerate(info) if sizes.get(a) == n == sizes.get(b)
    ]
    if len(selected) != len({(a, b) for a, b, _ in info}):
        return False
    return (
        prev.resolved(
            sizes, pairs, info, selected, "joint" if mode == "coupled" else "size"
        )
        == 0
    )


def build(search, mode, info):
    s = copy(search)
    if mode == "roster":
        A, lo, hi = search.A, search.lo, search.hi
        off = search.offsets[:-1]
        columns = [int(off[search.keys.index((x,))]) for x in info]
        rows = [columns]
        rhs = np.array([0.0])
    else:
        A, lo, hi = prev.formulate(
            search, info, "joint" if mode == "coupled" else "size"
        )
        groups = {}
        for i, (a, b, _) in enumerate(info):
            groups.setdefault((a, b), []).append(len(search.ind) + i)
        rows = list(groups.values())
        rhs = np.ones(len(rows))
    i, j = zip(*((r, x) for r, row in enumerate(rows) for x in row), strict=True)
    fixed = csc_matrix((np.ones(len(i)), (i, j)), shape=(len(rows), A.shape[1]))
    s.A = vstack([A, fixed], format="csc")
    s.lo = np.r_[lo, rhs]
    s.hi = np.r_[hi, rhs]
    return s


def require(problem, fine, low):
    cost = np.r_[fine, np.zeros(problem.A.shape[1] - len(fine))]
    ids, err = problem.next_plan(cost, np.empty((0, len(cost))), low)
    return (None, err) if err else (ids[ids < len(fine)], None)


def generate(search, builder, bank, raw, z, original, rules, truth):
    dec.check(search, bank, original, raw, z)
    init = src.named(original)
    fine, broad = search.costs(z)
    low = float(fine[search.offsets[:-1] + np.asarray(original["picks"])].sum())
    out = {}
    for m, info in messages(rules, truth).items():
        if satisfied(init, m, info):
            out[m] = original
            continue
        ids, err = require(builder(m, info), fine, low)
        if err:
            out[m] = {"failure": err}
            continue
        v = search.unpack(ids, fine, broad)
        v["regret"] = v.pop("fine")
        v["mismatch"] = 0
        plan = dec.attach(search, v, bank, raw)
        dec.check(search, bank, plan, raw, z)
        if not satisfied(src.named(plan), m, info):
            raise ValueError("Disclosed constraint failed")
        out[m] = plan
    bound = low
    for v in out.values():
        if "actions" in v:
            if v["regret"] < bound - 1e-5:
                raise ValueError("Non-nested constraints")
            bound = v["regret"]
    return {"given": [list(t) for t in truth], "plans": out}


@torch.no_grad()
def run(
    features, data, serial, plain, paired, root, tower, cells, refs, full, published
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.private(root)
    m, scores, h = prev.parent.base.load_bank(
        root, features, data, serial, plain, tower, cells, prev.parent.FIT
    )
    cfg = read(root / prev.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(prev.__file__))
        or h != cfg["paired"]
        or h != digest(paired / "paired.json")
        or digest(refs) != read(root / "reflection_decoder_grade/protocol.json")["refs"]
    ):
        raise ValueError("Inputs changed")
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    search = dec.Search(keys, vocab)
    rules = tuple(map(tuple, cfg["rules"]))
    raw, z = scores["height"]
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "previous": digest(root / prev.STUDY / "protocol.json"),
        "paired": h,
        "refs": digest(refs),
        "archives": cfg["archives"],
        "assisted": True,
    }
    cohort = store.old.cohort(paired, refs)

    @lru_cache(maxsize=32)
    def builder(mode, info):
        return build(search, mode, info)

    def process(i, items, sig):
        supplied = disclose(cohort[i - 1], rules)
        return generate(
            search,
            builder,
            m["bank"],
            raw[i - 1],
            z[i - 1].astype(float),
            items[0]["plans"]["height"],
            rules,
            supplied,
        )

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in (*prev.parent.base.fit.ARGS, "refs"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
