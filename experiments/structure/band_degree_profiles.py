"""Rank named slot degrees before looking up target histograms."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import band_degree_totals as prior

base = prior.base
store = prior.store
STUDY = "band_degree_profiles"
SPEC = Path("docs/band-degree-coverage.md")


def regions(bands):
    perm = np.random.default_rng(1428).permutation(bands)
    return {
        "intact": np.zeros_like(bands),
        "split": bands // 2,
        "permuted": perm // 2,
        "four": bands,
        "random4": perm,
        "slot": np.arange(len(bands)),
    }


def blocks(labels, partition):
    return [
        (m, np.unique(labels[:, m], axis=0))
        for k in np.unique(partition)
        for m in [np.flatnonzero(partition == k)]
    ]


def state(d):
    return 0 if not d else 1 if d % 2 else 2


def best(proposals, n):
    partial = [(0.0, (-1,) * n, 0)]
    for indices, options in proposals:
        buffers = [[], [], []]
        for score, x, degree in partial:
            for additional, values, d in options:
                v = list(x)
                for j, y in zip(indices, values, strict=True):
                    v[j] = y
                buffers[state(degree + d)].append(
                    (score + additional, tuple(v), degree + d)
                )
        partial = [
            r
            for bucket in buffers
            for r in sorted(bucket, key=lambda x: (-x[0], x[1]))[:4]
        ]
    winners = [list(v) for _, v, d in partial if state(d) == 2]
    if not winners or len(winners) > 4:
        raise ValueError("No valid profile")
    return winners


def prepare(bank, mass):
    result = []
    for ids, profiles in bank:
        z = np.zeros((len(mass), len(profiles)))
        for j, col in enumerate(ids):
            z += mass[:, col, profiles[:, j] + 1]
        degree = np.maximum(profiles, 0).sum(1)
        pools = []
        for mask in (degree == 0, degree % 2 == 1, (degree > 0) & (degree % 2 == 0)):
            ix = np.flatnonzero(mask)
            if len(ix):
                pools.append(ix[np.argsort(-z[:, ix], axis=1, kind="stable")[:, :4]])
        result.append(
            (
                ids.tolist(),
                profiles.tolist(),
                degree.tolist(),
                z,
                np.concatenate(pools, axis=1),
            )
        )
    return result


def one(data, i, width):
    return best(
        [
            (ids, [(float(scores[i, j]), profiles[j], degree[j]) for j in top[i]])
            for ids, profiles, degree, scores, top in data
        ],
        width,
    )


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.private(root)
    m, scores, h = base.load_bank(
        root, features, data, serial, plain, tower, cells, prior.FIT
    )
    keys, vocab, y, _ = base.fit.reg.train_rows(data, paired, {"paired": h}, 10000)
    search = prior.dec.Search(keys, vocab)
    if [list(k) for k in keys] != m["keys"] or list(map(len, vocab)) != list(
        map(len, m["vocab"])
    ):
        raise ValueError("Vocabulary")
    _, z = scores["height"]
    labels, mass = prior.degrees_and_mass(search, y.numpy(), z.astype(np.float64))
    rec = read(root / base.fit.STUDY / "all/done.json")
    bands = np.asarray(rec["bands"])[search.panels]
    choices = {k: prepare(blocks(labels, v), mass) for k, v in regions(bands).items()}
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "fit": prior.FIT,
        "paired": h,
        "bands": bands.tolist(),
        "slots": [k[0] for k in keys if len(k) == 1],
        "archives": {},
        "modules": [digest(Path(v.__file__)) for v in (base, prior, store)],
        "helpers": signature(
            ("boundary_bundles", "train_typed_links", "propose_bundle_graphs")
        ),
    }

    def process(i, items, sig):
        return {"proposals": {k: one(v, i - 1, len(bands)) for k, v in choices.items()}}

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in base.fit.ARGS:
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
