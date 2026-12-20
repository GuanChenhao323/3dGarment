"""Select independent continuous commands by simultaneous training coverage."""

import argparse
from pathlib import Path

import numpy as np
import torch
from bundle_neighbors import (
    DRAW,
    FILES,
    PILOT,
    TYPED,
    backbone,
    checked,
    collect,
    digest,
    expand,
    inputs,
    labels,
    named_keys,
    normalized,
    private,
    read,
    seal,
    signature,
)

ARMS = ("typed", "mode", "separate", "whole", "shift", "uniform")
LIMIT = 64


def intersecting(adj, weights):
    """Maximum positive-weight clique. Rank masks from the earliest neighbor."""
    n = len(adj)
    if not 0 < n <= LIMIT or len(weights) != n or min(weights) <= 0:
        raise ValueError("Invalid neighborhood")

    def indices(s):
        while s:
            bit = s & -s
            yield bit.bit_length() - 1
            s -= bit

    best = (-1.0, 0)

    def search(pool, skip, bits, total):
        nonlocal best
        if not pool:
            if not skip:
                best = max(best, (total, bits))
            return
        if total + sum(weights[j] for j in indices(pool)) < best[0] - 1e-12:
            return
        pivot = max(indices(pool | skip), key=lambda j: (adj[j] & pool).bit_count())
        for j in indices(pool & ~adj[pivot]):
            search(
                pool & adj[j],
                skip & adj[j],
                bits | (1 << (n - 1 - j)),
                total + weights[j],
            )
            pool ^= 1 << j
            skip |= 1 << j

    search((1 << n) - 1, 0, 0, 0.0)
    return [i for i in range(n) if best[1] & (1 << (n - 1 - i))]


def boxes(observations):
    # n training records x m generated stitches. Each entry stores class, log, mm.
    tags, logs, lengths = np.asarray(observations, dtype=float).transpose(2, 0, 1)
    tags = tags.astype(int)
    tags[tags > 4] -= 2
    t = np.exp(logs)
    value = t - (tags <= 2)
    tol = (3 - 1e-6) * t / np.maximum(lengths, 1e-12)
    low = np.maximum(np.where(tags <= 2, 0.0, 1.1), value - tol)
    high = np.minimum(np.where(tags <= 2, 0.5, 3.0), value + tol)
    high[tags == 0] = 0.0
    if not np.isfinite(value).all() or (low > high).any():
        raise ValueError("No legal training interval")
    return tags, value, low, high


def select(observations, old, weights, *, separate=False):
    tags, value, low, high = boxes(observations)
    valid = (tags[:, None, :] == tags[None, :, :]) & (
        low[:, None, :] <= high[None, :, :]
    )

    def clique(mask):
        connected = mask & mask.T
        np.fill_diagonal(connected, False)
        adj = [
            int.from_bytes(row.tobytes(), "little")
            for row in np.packbits(connected, axis=1, bitorder="little")
        ]
        return intersecting(adj, weights)

    keep = clique(valid.all(axis=2))
    shared = np.flatnonzero(valid.all(axis=(0, 1)))
    all_rows = list(range(len(tags)))

    def command(j, ix):
        c = int(tags[ix[0], j])
        if not c:
            return 0
        a, b = float(low[ix, j].max()), float(high[ix, j].min())
        if a > b or np.any(tags[ix, j] != c):
            raise ValueError("Inconsistent box")
        op = ["ease" if c < 3 else "gather", (c - 1) % 2]
        if old[j] and old[j][:2] == op and a <= old[j][2] <= b:
            return old[j]
        return [*op, float(np.clip(np.median(value[ix, j]), a, b))]

    joint = [command(j, keep) for j in range(len(old))]
    single = None
    if separate:
        single = [
            command(j, all_rows if j in shared else clique(valid[:, :, j]))
            for j in range(len(old))
        ]
    return joint, single, keep


def predict(plan, obj, prior, decoder, bank, index, sim, random):
    stitches = obj["stitches"]
    groups = labels(decoder, plan, bank, stitches)
    selected = {
        k: v[i]
        for k, v, i in zip(decoder.keys, decoder.vocab, plan["picks"], strict=True)
        if i
    }
    tags = named_keys(
        {k: v for k, v in selected.items() if len(k) == 1},
        {k: v for k, v in selected.items() if len(k) == 2},
        stitches,
    )
    ranks = [
        next(i for i, (x, y, _) in enumerate(group) if (a, b) == (x, y))
        for _, _, group, a, b in tags
    ]
    old = prior["typed"]
    rules = {"typed": old, "mode": prior["mode"]}
    common = set.intersection(*(set(index[h]) for h, _, _ in groups))
    ids = sorted(common)
    if not ids:
        return {
            "rules": {**dict.fromkeys(ARMS, old), **rules},
            "support": 0,
            "chosen": {},
            "pool": [],
        }
    addresses = [None] * len(stitches)
    for h, ix, options in groups:
        if [old[i] for i in ix] not in options:
            raise ValueError("Lost typed command")
        for i in ix:
            addresses[i] = h, ranks[i]

    def row(i):
        return [tuple(column[j] for column in index[h][i]) for h, j in addresses]

    chosen = {}
    for k, similarity in (("whole", sim[0]), ("shift", sim[1]), ("uniform", None)):
        if similarity is None:
            pool = sorted(ids, key=lambda i: random[i])[:LIMIT]
            weights = [1.0] * len(pool)
        else:
            pool = sorted(ids, key=lambda i: -similarity[i])[:LIMIT]
            w = np.exp(10 * similarity[pool].astype(float))
            weights = (w / w.sum()).tolist()
        batch = [row(i) for i in pool]
        joint, sep, winners = select(batch, old, weights, separate=k == "whole")
        rules[k] = joint
        chosen[k] = [pool[j] for j in winners]
        if k == "whole":
            rules["separate"] = sep
            kept = pool
    for vector in rules.values():
        expand(obj, vector)
    return {"rules": rules, "support": len(ids), "chosen": chosen, "pool": kept}


@torch.no_grad()
def run(features, data, serial, plain, paired, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in FILES}
    fit = root / "typed_fit/all/done.json"
    _, x, cfg = backbone(features, data, serial, plain, "train")
    _, q, cfg2 = backbone(features, data, serial, plain, "val")
    m = src["typed_draw"][0]
    if not (
        cfg == cfg2
        and len(x) == 10000
        and len(q) == 500
        and h["typed_transfer"] == TYPED
        and h["draw"] == DRAW
        and m["fit"] == digest(fit)
        and m["paired"] == cfg["paired"]
        and src["typed_transfer"][0]["sources"]["typed_draw"] == h["typed_draw"]
    ):
        raise ValueError("Wrong archives")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": digest(Path("docs/program-boxes.md")),
        "data": digest(data / "protocol.json"),
        "plain": digest(plain / "done.json"),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    *FILES.values(),
                    "bundle_neighbors",
                    "program_capacity",
                    "partner_flags",
                    "train_amount_selector",
                    "train_pair_readout",
                    "read_bundle_roles",
                    "draw_typed_construction",
                    "redraw_drafts",
                    "decode_boundary_bundles",
                )
            ),
        },
    }
    model = read(fit)
    decoder, lookup = collect(data, paired, cfg, model)
    dist = -(normalized(q) @ normalized(x).T).numpy()
    random = np.random.default_rng(1212).permutation(len(x))
    index = {
        h: dict(zip(ids.tolist(), records, strict=True))
        for h, (ids, records) in lookup.items()
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        t, p, d = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            t["input"] == d["input"]
            and p["input"]["typed_draw"] == sig["typed_draw"]
            and p["input"]["draw"] == sig["draw"]
        ):
            raise ValueError("Image mismatch")
        obj = d["drawings"][d["owners"]["joint"]]["free"]["drawing"]["geometry"]
        result = predict(
            t["plans"]["joint"],
            obj,
            p["rules"],
            decoder,
            model["bank"],
            index,
            -dist[[i - 1, (i + 249) % 500]],
            random,
        )
        rows.append({"rank": i, "input": sig, **result})
        if i % 100 == 0:
            print("predicted", i, flush=True)
    seal(root / "program_boxes", stamp, rows, first)
    print(
        "supported",
        sum(r["support"] > 0 for r in rows),
        "changed",
        sum(r["rules"]["whole"] != r["rules"]["typed"] for r in rows),
        digest(root / "program_boxes" / ("first" if first else "all") / "done.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
