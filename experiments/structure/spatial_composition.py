"""Complementary exchanges of training plans with identical cross-band edge use."""

from collections import defaultdict

import numpy as np
import torch
from boundary_bundles import compile_actions
from extract_frozen_vision import DIM
from mate_image_features import D

from sewable.gen.stitch_program import compact


def named(row):
    return compact(
        [[list(k), 1 if len(k) == 1 else len(v)] for k, v in sorted(row.items()) if v]
    )


def interface(row, lower):
    return tuple(
        sorted(
            (name, edge)
            for k, links in row.items()
            if len(k) == 2
            for a, b, _ in links
            for name, edge in zip(k, (a, b), strict=True)
            if lower[name,] != lower[k]
        )
    )


def combine(a, b, lower):
    return {
        k: v
        for r, side in ((a, False), (b, True))
        for k, v in r.items()
        if lower[k] == side
    }


def schedule(rows, lower):
    rng = np.random.default_rng(1254)
    groups = defaultdict(list)
    peer = np.arange(len(rows))
    parts = []
    for i, row in enumerate(rows):
        groups[interface(row, lower)].append(i)
        parts.append(
            [
                named({k: v for k, v in row.items() if lower[k] == side})
                for side in (False, True)
            ]
        )
    for ids in groups.values():
        for _ in range(8):
            pool = [i for i in ids if peer[i] == i]
            if len(pool) < 2:
                break
            rng.shuffle(pool)
            for i, j in zip(pool[::2], pool[1::2]):
                if any(a == b for a, b in zip(parts[i], parts[j], strict=True)):
                    continue
                products = [
                    combine(rows[a], rows[b], lower) for a, b in ((i, j), (j, i))
                ]
                if any(
                    not any(len(k) == 2 and v for k, v in r.items()) for r in products
                ):
                    continue
                if any(
                    sum(1 + len(v) for k, v in r.items() if len(k) == 1 and v) > 320
                    for r in products
                ):
                    continue
                for r in products:
                    compile_actions(r)
                peer[i] = j
                peer[j] = i
    return torch.from_numpy(peer).long(), len(groups)


def exchange(y, peer, lower):
    if not torch.equal(peer[peer], torch.arange(len(y))) or len(peer) != len(y):
        raise ValueError("Exchange must be an involution")
    z = y.clone()
    z[:, lower] = y[peer][:, lower]
    return z


def visual(x, peer):
    if x.shape[1] != 4 * DIM + D or D != 12 * 12 * 10:
        raise ValueError("Unexpected channels")
    y = x.clone()
    for s in (slice(2 * DIM, 4 * DIM), slice(-D // 2, None)):
        y[:, s] = x[peer, s]
    return y


def prepare(keys, vocab, y, typed, parent, bands):
    table = list(
        zip(
            (key for key, t in zip(keys, vocab, strict=True) for _ in t),
            (v for t in vocab for v in t),
            strict=True,
        )
    )

    def decode(v):
        return [dict(table[j] for j in row if table[j][1]) for row in v.tolist()]

    rows = decode(y)
    lower = {k: t >= 2 for k, t in zip(keys, bands, strict=True)}
    peer, count = schedule(rows, lower)
    mask = torch.tensor([lower[k] for k in keys])
    structure = exchange(y, peer, mask)
    labels = exchange(typed, peer, mask)
    if not torch.equal(parent[labels], structure) or not torch.equal(
        exchange(labels, peer, mask), typed
    ):
        raise ValueError("Changed target frequencies")
    before = {named(r) for r in rows}
    synth = []
    for i, (j, r) in enumerate(zip(peer.tolist(), decode(structure), strict=True)):
        if i == j:
            continue
        if r != combine(rows[i], rows[j], lower):
            raise ValueError("Corrupt splice")
        compile_actions(r)
        synth.append(named(r))
    return (
        peer,
        structure,
        labels,
        sorted(set(synth)),
        {
            "interfaces": count,
            "mixed": len(synth),
            "graphs": len(set(synth)),
            "new_graphs": len(set(synth) - before),
            "new_rows": sum(r not in before for r in synth),
            "typed_changes": int((labels != typed).sum()),
            "structure_changes": int((structure != y).sum()),
        },
    )
