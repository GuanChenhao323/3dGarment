"""Optimize free-edge positions on the generated sewn order without reference access."""

import argparse
from collections import Counter
from math import prod
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest
from seam_fragments import signature

from experiments.structure import band_degree_totals as prior

SPEC = Path("docs/rank-mask-energy.md")
STUDY = "rank_mask_energy"
ARMS = ("mask", "balanced", "peak")
store = prior.store
dec = prior.dec


def maximize(sizes, terms):
    """Eliminate the cheapest current scope. Axes always follow sorted names."""
    left = set(sizes)
    tape = []
    work = list(terms)
    while left:
        scopes = {p: {p} for p in left}
        for axes, _ in work:
            for p in axes:
                scopes[p].update(axes)
        x = min(left, key=lambda p: (prod(sizes[q] for q in sorted(scopes[p])), p))
        scope = sorted(scopes[x])
        block = np.zeros(tuple(sizes[q] for q in scope))
        keep = []
        for axes, values in work:
            if x in axes:
                if list(axes) != sorted(set(axes)):
                    raise ValueError("Bad scope")
                block += values.reshape(
                    tuple(sizes[q] if q in axes else 1 for q in scope)
                )
            else:
                keep.append((axes, values))
        axis = scope.index(x)
        scope.remove(x)
        tape.append((x, scope, block.argmax(axis)))
        keep.append((tuple(scope), block.max(axis)))
        work = keep
        left.remove(x)
    value = sum(float(v) for _, v in work)
    if not np.isfinite(value):
        return None
    choices = {}
    for x, scope, back in reversed(tape):
        choices[x] = int(back[tuple(choices[q] for q in scope)])
    return value, choices


def ports(m):
    return [i for i, b in enumerate(m) if b]


def factors(s, picks):
    """Promote each possible panel mask to a state and compile edge compatibility."""
    masks = {}
    maps = {}
    factors = {}
    for g, (key, opts, j) in enumerate(zip(s.keys, s.vocab, picks, strict=True)):
        if not j:
            continue
        v = opts[j]
        offset = s.offsets[g]
        if len(key) == 1:
            p = key[0]
            ids = [k for k, w in enumerate(opts) if w and sum(w) == sum(v)]
            masks[p] = [opts[k] for k in ids]
            maps[p] = [dict(zip(ports(v), ports(w), strict=True)) for w in masks[p]]
            factors[g] = (key, offset + np.array(ids))
        else:
            p, q = key
            axes = (p,) if p == q else key
            lookup = {w: offset + k for k, w in enumerate(opts)}
            tab = np.full(tuple(len(maps[x]) for x in axes), -1)
            for t in np.ndindex(tab.shape):
                a, b = maps[p][t[0]], maps[q][t[-1]]
                out = tuple((a[i], b[j], f) for i, j, f in v)
                tab[t] = lookup.get(out, -1)
            factors[g] = (axes, tab)
    return masks, factors


def indices(s, fac, choice):
    codes = s.offsets[:-1].copy()
    for g, (axes, mat) in fac.items():
        codes[g] = mat[tuple(choice[x] for x in axes)]
    if min(codes) < 0:
        raise ValueError("Unsupported link")
    return codes


def optimize(s, masks, fac, z, peaks, arm):
    freq = Counter(
        x for g, (axes, _) in fac.items() if len(s.keys[g]) == 2 for x in axes
    )
    terms = []
    for g, (axes, mat) in fac.items():
        key = s.keys[g]
        weight = 1.0
        if len(key) == 2 and arm != "unit":
            weight = 0.0 if arm == "mask" else sum(0.5 / freq[x] for x in key)
        score = peaks if arm == "peak" and len(key) == 2 else z
        terms.append((axes, np.where(mat >= 0, score[mat] * weight, -np.inf)))
    val, c = maximize({x: len(m) for x, m in masks.items()}, terms)
    ids = indices(s, fac, c)
    if abs(sum(t[tuple(c[x] for x in a)] for a, t in terms) - val) > 1e-6:
        raise ValueError("Incorrect traceback")
    return ids


def generate(s, bank, original, raw, z):
    dec.check(s, bank, original, raw, z)
    masks, fac = factors(s, original["picks"])
    peak = np.maximum.reduceat(
        raw, np.cumsum([0] + [max(1, len(e)) for e in bank])[:-1]
    ).astype(float)
    scores = s.costs(z)
    out = {}
    for name in ("unit", *ARMS):
        ids = optimize(s, masks, fac, z, peak, name)
        v = s.unpack(ids, *scores)
        v["regret"] = v.pop("fine")
        v["mismatch"] = 0
        if name == "unit":
            if abs(v["regret"] - original["regret"]) > 1e-5:
                raise ValueError("Unit optimum drift")
            continue
        plan = dec.attach(s, v, bank, raw)
        dec.check(s, bank, plan, raw, z)
        out[name] = plan
    return {"plans": out}


def decoder(m):
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in opts]
        for k, opts in zip(keys, m["vocab"], strict=True)
    ]
    return dec.Search(keys, vocab)


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.private(root)
    m, scores, h = prior.base.load_bank(
        root, features, data, serial, plain, tower, cells, prior.FIT
    )
    if h != digest(paired / "paired.json"):
        raise ValueError("Changed split")
    s = decoder(m)
    raw, z = scores["height"]
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "fit": prior.FIT,
        "paired": h,
        "archives": {prior.base.STUDY: prior.CONTROL},
        "modules": [
            digest(Path(v.__file__))
            for v in (prior, prior.base, store, dec, prior.base.fit)
        ],
        "helpers": signature(
            (
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "boundary_bundles",
                "train_typed_links",
                "plan_typed_links",
            )
        ),
    }

    def process(i, items, sig):
        old = items[0]["plans"]["height"]
        return generate(s, m["bank"], old, raw[i - 1], z[i - 1].astype(float))

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in prior.base.fit.ARGS:
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
