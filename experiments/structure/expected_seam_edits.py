"""Select a legal sewing plan by expected local symmetric differences."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest
from scipy.sparse import csr_matrix
from seam_fragments import signature

from experiments.structure import band_degree_totals as prev

base = prev.base
dec = prev.dec
store = prev.store
SPEC = Path("docs/expected-seam-edits.md")
STUDY = "expected_seam_edits"
ARMS = ("height", "edge", "late", "joint")


def incidence(search, bank, typed):
    # Each refinement is a separate sample in the local probability space.
    items = {}
    rows = []
    cols = []
    parents = []
    for group, (key, opts) in enumerate(zip(search.keys, search.vocab, strict=True)):
        for local, v in enumerate(opts):
            h = search.offsets[group] + local
            for entry in bank[h] or [None]:
                if len(key) == 1:
                    atoms = [(group, j) for j in range(len(v))]
                else:
                    roles = entry[0] if entry else []
                    atoms = [
                        (group, i, j, f, (c - 2 if c > 4 else c) if typed else -1)
                        for (i, j, f), c in zip(v, roles, strict=True)
                    ]
                if len(set(atoms)) != len(atoms):
                    raise ValueError("Duplicate item")
                for a in atoms:
                    rows.append(len(parents))
                    cols.append(items.setdefault(a, len(items)))
                parents.append(h)
    matrix = csr_matrix(
        (np.ones(len(cols)), (rows, cols)), shape=(len(parents), len(items))
    )
    return matrix, np.array(parents)


def expected(matrix, probs):
    return (matrix @ (2 * (matrix.T @ probs.T) - 1)).T


def utilities(search, bank, raw, parents):
    result = {}
    groups = search.groups[parents]
    start = np.r_[0, 1 + np.flatnonzero(np.diff(groups))]
    if len(start) != len(search.keys):
        raise ValueError("Groups")
    v = raw.astype(float)
    p = np.exp(v - np.maximum.reduceat(v, start, axis=1)[:, groups])
    p /= np.add.reduceat(p, start, axis=1)[:, groups]
    left = np.r_[0, 1 + np.flatnonzero(np.diff(parents))]
    structural = np.add.reduceat(p, left, axis=1)
    for k in ("edge", "joint"):
        mat, index = incidence(search, bank, k == "joint")
        if not np.array_equal(index, parents) or len(left) != len(search.ind):
            raise ValueError("Wrong option order")
        utility = expected(mat, p)
        best = np.maximum.reduceat(utility, left, axis=1)
        # Retain original logit order among tied refinements.
        z = np.where(utility == best[:, parents], v, v.min(axis=1, keepdims=True) - 1)
        if k == "edge" and not np.array_equal(z, v):
            raise ValueError("Pair-only utility depends on operations")
        result[k] = (best + 1e-8 * structural, z)
    return result


def generate(search, bank, raw, merged, values, old):
    dec.check(search, bank, old, raw, merged)
    plans = {}
    for k, (scores, logits) in values.items():
        plan = search.decode(scores)["joint"]
        result = dec.attach(search, plan, bank, logits)
        dec.check(search, bank, result, logits, scores)
        plans[k] = result
    edge = plans["edge"]
    late = dec.attach(search, edge, bank, values["joint"][1])
    dec.check(search, bank, late, values["joint"][1], values["edge"][0])
    for field in ("picks", "actions", "slots", "stitches"):
        if edge.get(field) != late.get(field):
            raise ValueError("Layout change")
    plans["late"] = late
    if "actions" in plans["joint"]:
        score = values["joint"][0]

        def total(p):
            return score[search.offsets[:-1] + np.array(p["picks"])].sum()

        for alternative in (old, edge):
            if (
                "actions" in alternative
                and total(plans["joint"]) < total(alternative) - 1e-5
            ):
                raise ValueError("Inferior typed objective")
    return {"plans": plans}


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.private(root)
    m, scores, h = base.load_bank(
        root, features, data, serial, plain, tower, cells, prev.FIT
    )
    if h != digest(paired / "paired.json"):
        raise ValueError("Wrong split")
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    search = dec.Search(keys, vocab)
    raw, z = scores["height"]
    utilities_by_arm = utilities(
        search, m["bank"], raw[: 500 if full else 8], np.array(m["parent"])
    )
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "fit": prev.FIT,
        "paired": h,
        "archives": {base.STUDY: prev.CONTROL},
        "modules": [
            digest(Path(v.__file__)) for v in (base, store, dec, base.fit, prev)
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
        j = i - 1
        options = {k: (a[j], b[j]) for k, (a, b) in utilities_by_arm.items()}
        return generate(
            search, m["bank"], raw[j], z[j], options, items[0]["plans"]["height"]
        )

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in base.fit.ARGS:
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
