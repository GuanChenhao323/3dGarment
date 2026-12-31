"""Predict panel and stitch counts by marginalizing observed slot-degree profiles."""

import argparse
from copy import copy
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read
from scipy.sparse import csc_matrix, vstack
from seam_fragments import signature

from experiments.structure import draw_supervision as store
from experiments.structure import predict_height_routing as base

SPEC = Path("docs/band-degree-totals.md")
STUDY = "band_degree_totals"
FIT = "5604f9cbde30b0f753a97a2a50ed18768871e71b2d7734ab20cb7b2053849872"
CONTROL = "e4a19b6a382c77c54efde20bc9661718a384cc99b84e62bc4d29fe5a11145fab"
ARMS = ("intact", "split", "permuted")
dec = base.dec


def profile_distribution(degrees, logmass):
    # A negative degree denotes an absent panel. Zero is an isolated panel.
    profiles = np.unique(degrees, axis=0)
    logits = np.zeros((len(logmass), len(profiles)), dtype=float)
    for j in range(profiles.shape[1]):
        logits += logmass[:, j, profiles[:, j] + 1]
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    totals = np.stack(
        ((profiles >= 0).sum(axis=1), np.maximum(0, profiles).sum(axis=1)), axis=1
    )
    keys, ids = np.unique(totals, axis=0, return_inverse=True)
    aggregated = np.zeros((len(prob), len(keys)))
    np.add.at(aggregated.T, ids.ravel(), prob.T)
    return keys, aggregated, len(profiles)


def combine(parts):
    keys, masses, _ = parts[0]
    if len(parts) == 2:
        second, prob, _ = parts[1]
        keys = (keys[:, None, :] + second[None, :, :]).reshape(-1, 2)
    elif len(parts) != 1:
        raise ValueError("Expected one or two blocks")
    p, e = keys.T
    legal = (e % 2 == 0) & (e > 0) & (p > 0)
    totals, ids = np.unique(keys[legal], axis=0, return_inverse=True)
    totals[:, 1] //= 2
    result = []
    for i, v in enumerate(masses):
        joint = v if len(parts) == 1 else np.outer(v, prob[i]).ravel()
        score = np.bincount(ids.ravel(), weights=joint[legal], minlength=len(totals))
        if not np.isfinite(score.sum()) or score.sum() <= 0:
            raise ValueError("No possible total")
        order = np.argsort(-score, kind="stable")
        result.append(totals[order[score[order] > 0][:4]].tolist())
    return result


def rank(degrees, logmass, bands):
    mask = np.array(bands) >= 2
    if not mask.any() or mask.all():
        raise ValueError("No split")
    random = np.random.default_rng(1428).permutation(mask)
    choices = {}
    sizes = {}
    for name, blocks in zip(
        ARMS, ([np.ones_like(mask)], [~mask, mask], [~random, random]), strict=True
    ):
        parts = [
            profile_distribution(degrees[:, sel], logmass[:, sel]) for sel in blocks
        ]
        choices[name] = combine(parts)
        sizes[name] = [
            [int(x.sum()), r[2], len(r[0])] for x, r in zip(blocks, parts, strict=True)
        ]
    return choices, sizes


def degrees_and_mass(search, y, z):
    cols = np.flatnonzero(search.panels)
    codes = np.array(
        [
            sum(v) if v and len(k) == 1 else -1
            for k, opts in zip(search.keys, search.vocab, strict=True)
            for v in opts
        ]
    )
    train = codes[y[:, cols]]
    n = np.maximum(0, train).sum(axis=1)
    if n.sum() != 603324 or np.any(n % 2):
        raise ValueError("Wrong degree labels")
    mass = np.full((len(z), len(cols), int(codes.max() + 2)), -np.inf)
    for j, k in enumerate(cols):
        for t in range(search.offsets[k], search.offsets[k + 1]):
            idx = codes[t] + 1
            mass[:, j, idx] = np.logaddexp(mass[:, j, idx], z[:, t])
    return train, mass


def constrain(s):
    d = copy(s)
    rows = np.stack((s.classes * s.is_panel, s.classes * (~s.is_panel)))
    d.A = vstack([s.A, csc_matrix(rows)], format="csc")
    d.lo = np.r_[s.lo, 0.0, 0.0]
    d.hi = np.r_[s.hi, 0.0, 0.0]
    return d


def counts(plan):
    return [len(plan["slots"]), len(plan["stitches"])]


def generate(search, restricted, bank, raw, z, original, orders):
    dec.check(search, bank, original, raw, z)
    fine, broad = search.costs(z)
    baseids = search.offsets[:-1] + np.asarray(original["picks"])
    lower = fine[baseids].sum()
    actual = counts(original)
    cache = {tuple(actual): "height"}
    result = {}
    for k in ARMS:
        wanted = orders[k][0]
        key = tuple(wanted)
        if key in cache:
            result[k] = {"reuse": cache[key]}
            continue
        restricted.lo[-2:] = wanted
        restricted.hi[-2:] = wanted
        ids, error = restricted.next_plan(fine, np.empty((0, len(fine))), lower)
        if error:
            result[k] = {"failure": error}
        else:
            v = restricted.unpack(ids, fine, broad)
            v["regret"] = v.pop("fine")
            v["mismatch"] = 0
            v = dec.attach(search, v, bank, raw)
            dec.check(search, bank, v, raw, z)
            if counts(v) != wanted:
                raise ValueError("Incorrect constrained count")
            result[k] = {"plan": v}
        cache[key] = k
    return {"initial": actual, "orders": orders, "proposals": result}


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.private(root)
    m, scores, h = base.load_bank(
        root, features, data, serial, plain, tower, cells, FIT
    )
    cfg = {"paired": h}
    keys, vocab, y, _ = base.fit.reg.train_rows(data, paired, cfg, 10000)
    if [list(k) for k in keys] != m["keys"] or list(map(len, vocab)) != list(
        map(len, m["vocab"])
    ):
        raise ValueError("Training vocabulary changed")
    search = dec.Search(keys, vocab)
    restricted = constrain(search)
    raw, z = scores["height"]
    z = z.astype(np.float64)
    labels, logmass = degrees_and_mass(search, y.numpy(), z)
    rec = read(root / base.fit.STUDY / "all/done.json")
    options, sizes = rank(labels, logmass, np.asarray(rec["bands"])[search.panels])
    print("training profiles", sizes, flush=True)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "fit": FIT,
        "paired": h,
        "sizes": sizes,
        "archives": {base.STUDY: CONTROL},
        "modules": [digest(Path(v.__file__)) for v in (base, store, dec, base.fit)],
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
        j = i - 1
        return generate(
            search,
            restricted,
            m["bank"],
            raw[j],
            z[j],
            old,
            {k: options[k][j] for k in ARMS},
        )

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in base.fit.ARGS:
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
