"""Select optional reflected panel links jointly with mask and partner decisions."""

import argparse
import warnings
from collections import defaultdict
from itertools import pairwise, product
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, vstack

from experiments.structure import reflected_stitches as src
from experiments.structure import repeated_presence as parent

SPEC = Path("docs/reflection-decoder.md")
STUDY = "reflection_decoder"
ARMS = ("size", "mask", "joint")
TAU = float(np.log(9) / 2)
dec = parent.dec
store = parent.store


def edge(a, b, f):
    return min(a, b), max(a, b), int(f) % 2


def resolved(sizes, stitches, rules, active, mode):
    incidence = sum(sizes.get(x) == n for a, b, n in rules for x in (a, b))
    if len(set(active)) != len(active):
        raise ValueError("Repeated link")
    pairs = []
    for i in active:
        a, b, n = rules[i]
        if sizes.get(a) != n or sizes.get(b) != n:
            raise ValueError("Ineligible link")
        pairs.append((a, b))
    r = src.reflection(sizes, pairs)
    used = {x for a, b, _ in stitches for x in (a, b)}
    if mode != "size" and any(r[e] not in used for e in used if e in r):
        return None
    seams = {edge(*s) for s in stitches}
    if mode == "joint" and any(
        edge(r[a], r[b], f) not in seams for a, b, f in seams if a in r and b in r
    ):
        return None
    return incidence - 2 * len(active)


def formulate(search, rules, mode):
    # Original options, then binary links, then a binary opt-out for each incidence.
    N = len(search.ind)
    L = len(rules)
    blocks = defaultdict(list)
    for t, (a, b, n) in enumerate(rules):
        blocks[a].append((t, b, n))
        blocks[b].append((t, a, n))
    if any(
        len({b for _, b, _ in q}) > 1 or len({n for _, _, n in q}) != len(q)
        for q in blocks.values()
    ):
        raise ValueError("Overlapping rules")
    sizes = defaultdict(list)
    masks = defaultdict(list)
    joins = defaultdict(list)
    for key, options, start in zip(
        search.keys, search.vocab, search.offsets[:-1], strict=True
    ):
        for j, v in enumerate(options, int(start)):
            if not v:
                continue
            if len(key) == 1:
                sizes[key[0], len(v)].append(j)
                masks[key[0], tuple(v)].append(j)
            else:
                for i, k, f in v:
                    joins[edge((key[0], i), (key[1], k), f)].append(j)
    entries = []
    bounds = []

    def row(plus, minus, hi, lo=-np.inf):
        for ids, c in [(plus, 1), (minus, -1)]:
            entries.extend((len(bounds), j, c) for j in ids)
        bounds.append((lo, hi))

    for t, (a, b, n) in enumerate(rules):
        for h, (x, y) in enumerate(((a, b), (b, a))):
            row(sizes[x, n], [N + t, N + L + 2 * t + h], 0, 0)
            if mode != "size":
                for (name, v), cols in list(masks.items()):
                    if name == x and len(v) == n and cols:
                        row(cols + [N + t], masks.get((y, v[::-1]), []), 1)
    if mode == "joint":
        for ((x, i), (y, j), f), cols in joins.items():
            for (s, u, n), (t, v, m) in product(blocks[x], blocks[y]):
                if i >= n or j >= m or (x == y and s != t):
                    continue
                other = edge((u, n - 1 - i), (v, m - 1 - j), f)
                flags = sorted({N + s, N + t})
                row(cols + flags, joins.get(other, []), len(flags))
    ii, jj, vv = zip(*entries, strict=True)
    mat = coo_matrix(
        (np.array(vv, float), (ii, jj)), shape=(len(bounds), N + 3 * L)
    ).tocsc()
    mat.eliminate_zeros()
    lo, hi = np.asarray(bounds).T
    from scipy.sparse import csc_matrix, hstack

    pad = hstack([search.A, csc_matrix((len(search.lo), 3 * L))])
    return vstack([pad, mat], format="csc"), np.r_[search.lo, lo], np.r_[search.hi, hi]


def optimize(problem, fine, L, cap):
    mat, lo, hi = problem
    cost = np.r_[fine, np.zeros(L), np.full(2 * L, TAU)]
    keep = np.flatnonzero(cost <= cap + 1e-6)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        sol = milp(
            cost[keep],
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(mat[:, keep], lo, hi),
            options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
        )
    if sol.status == 1:
        return None
    if not sol.success:
        raise ValueError(sol.message)
    ids = keep[np.flatnonzero(np.rint(sol.x))]
    z = mat @ np.isin(np.arange(len(cost)), ids).astype(float)
    if (
        np.any(z < lo)
        or np.any(z > hi)
        or abs(cost[ids].sum() - sol.fun) > 1e-5
        or sol.fun > cap + 1e-5
    ):
        raise ValueError("Bad extended assignment")
    active = ids[(ids >= len(fine)) & (ids < len(fine) + L)] - len(fine)
    return ids[ids < len(fine)], active.tolist(), float(sol.fun)


def decode(search, rules, problems, bank, raw, z, original):
    dec.check(search, bank, original, raw, z)
    sizes, seams = src.named(original)
    both = [i for i, (a, b, n) in enumerate(rules) if sizes.get(a) == n == sizes.get(b)]
    fine, broad = search.costs(z)
    init = search.offsets[:-1] + np.asarray(original["picks"])
    low = float(fine[init].sum())
    out = {}
    for m in ARMS:
        # A solution attaining the parent lower bound needs no solve.
        slack = resolved(sizes, seams, rules, both, m)
        if slack == 0:
            ids, active, value = init, both, low
        else:
            opt = optimize(
                problems[m],
                fine,
                len(rules),
                low
                + TAU
                * (
                    slack
                    if slack is not None
                    else 2 * len(both) + resolved(sizes, seams, rules, both, "size")
                ),
            )
            if opt is None:
                out[m] = {"failure": "node_limit"}
                continue
            ids, active, value = opt
        v = search.unpack(ids, fine, broad)
        v["regret"] = v.pop("fine")
        v["mismatch"] = 0
        plan = dec.attach(search, v, bank, raw)
        dec.check(search, bank, plan, raw, z)
        misses = resolved(*src.named(plan), rules, active, m)
        if (
            misses is None
            or abs(plan["regret"] + TAU * misses - value) > 1e-5
            or plan["regret"] < low - 1e-5
        ):
            raise ValueError("Illegal mirror or objective")
        out[m] = {**plan, "active": active, "misses": misses, "objective": value}
    objectives = [s["objective"] for s in out.values() if "objective" in s]
    if any(x > y + 1e-5 for x, y in pairwise(objectives)):
        raise ValueError("Non-nested objective")
    return {"plans": out}


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.private(root)
    m, scores, h = parent.base.load_bank(
        root, features, data, serial, plain, tower, cells, parent.FIT
    )
    fit = root / src.prior.fit.STUDY / "all.json"
    if (
        digest(fit) != src.prior.FIT
        or digest(paired / "paired.json") != h
        or h != src.prior.fit.PAIRED
    ):
        raise ValueError("Different training")
    rules = [k[:3] for k in read(fit)["rules"]]
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    search = dec.Search(keys, vocab)
    problems = {a: formulate(search, rules, a) for a in ARMS}
    raw, z = scores["height"]
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "fit": parent.FIT,
        "links": src.prior.FIT,
        "paired": h,
        "rules": rules,
        "weight": TAU,
        "archives": {src.HEIGHT: parent.CONTROL},
        "modules": [
            digest(Path(v.__file__)) for v in (src, parent, parent.base, dec, store)
        ],
    }
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: decode(
            search,
            rules,
            problems,
            m["bank"],
            raw[i - 1],
            z[i - 1].astype(float),
            items[0]["plans"]["height"],
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in parent.base.fit.ARGS:
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
