"""Check S352 files and scores against every eligible proposal in the pooled lists.

The comparison is necessary for optimality. It does not replace full integer search.
"""

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import linked_layouts as draw

store = draw.store
prior = draw.prior
dec = draw.dec


def check_scores(offsets, draws):
    if set(draws) != set(draw.ARMS) or np.any(draws["ranked"]):
        raise ValueError("Changed reference")
    a, b = draws["linked"], draws["permuted"]
    if a.shape != b.shape or a.shape != (3, offsets[-1]) or not np.isfinite(a).all():
        raise ValueError("Bad draws")
    # All entries in a slot must follow the same permutation of the three rows.
    matches = np.stack(
        [np.all(a[list(p)] == b, axis=0) for p in permutations(range(3))]
    )
    if not np.logical_and.reduceat(matches, offsets[:-1], axis=1).any(axis=0).all():
        raise ValueError("Broken score pairing")


def dominance(cost, ids, used, candidates):
    if ids is None:
        raise ValueError("Missing assignment")
    allowed = [intvec for key, intvec in candidates if key not in used]
    if not allowed or cost[ids].sum() > min(cost[t].sum() for t in allowed) + 1e-5:
        raise ValueError("Cheaper available assignment")


def check_case(search, bank, initial, row, raw, merged, draws):
    check_scores(search.offsets, draws)
    if set(row) != set(draw.ARMS) or any(len(seq) != 3 for seq in row.values()):
        raise ValueError("Missing list")

    def unpack(v):
        dec.check(search, bank, v, raw, merged)
        ids = search.offsets[:-1] + np.asarray(v["picks"])
        if not np.array_equal(search.groups[ids], np.arange(len(search.keys))):
            raise ValueError("Slot drift")
        return tuple(search.classes[ids]), ids

    top = unpack(initial)
    entries = {
        k: [unpack(v) if "actions" in v else None for v in seq]
        for k, seq in row.items()
    }
    pool = [top] + [q for seq in entries.values() for q in seq if q is not None]
    dominance(search.costs(merged)[0], top[1], set(), pool)
    for k, seq in entries.items():
        used = {top[0]}
        for j, entry in enumerate(seq):
            if entry is None:
                if row[k][j].get("failure") not in ("node_limit", "exhausted"):
                    raise ValueError("Bad failure")
                continue
            key, ids = entry
            if key in used:
                raise ValueError("Graph repeated")
            dominance(search.costs(merged + draws[k][j])[0], ids, used, pool)
            used.add(key)
    return len(pool) - 1


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, receipt):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = root / draw.STUDY
    cfg = read(src / "protocol.json")
    if (
        cfg["code"] != digest(Path(draw.__file__))
        or cfg["spec"] != digest(draw.SPEC)
        or cfg["modules"]
        != [
            digest(Path(m.__file__)) for m in (store, prior, dec, draw.noise, prior.fit)
        ]
        or cfg["helpers"] != dec.signature(cfg["helpers"])
        or cfg["archives"] != {prior.STUDY: draw.CONTROL}
    ):
        raise ValueError("Source drift")
    a = store.old.bind(src, receipt)
    b = store.old.bind(root / prior.STUDY, draw.CONTROL)
    m, scores, source = prior.load_bank(
        root, features, data, serial, plain, tower, cells, cfg["fit"]
    )
    keys, vocab, y, _ = prior.fit.reg.train_rows(
        data, paired, {"paired": source}, 10000
    )
    if source != cfg["paired"] or prior.fit.reg.compact(
        [keys, vocab]
    ) != prior.fit.reg.compact([m["keys"], m["vocab"]]):
        raise ValueError("Changed training")
    search = dec.Search(keys, vocab)
    raw, merged = scores["joint"]
    generator = draw.noise.Linked(np.asarray(y), search.groups)
    n = 0
    for i in range(1, 501):
        row = store.old.checked(src, a, i)
        if row["input"] != {prior.STUDY: b[f"case_{i:03d}.json"]}:
            raise ValueError("Wrong pairing")
        initial = store.old.checked(root / prior.STUDY, b, i)["plans"]["joint"]
        n += check_case(
            search,
            m["bank"],
            initial,
            row["lists"],
            raw[i - 1],
            merged[i - 1],
            generator.sample(i),
        )
        if i % 50 == 0:
            print(i, n, flush=True)
    print(
        "verified 500 primary plans,",
        n,
        "additional plans,",
        4500 - n,
        "rejections",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in prior.fit.height.ARGS:
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    run(**vars(p.parse_args()))
