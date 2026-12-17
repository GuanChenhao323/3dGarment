"""Choose co-occurring numerical requests from training data and predicted addresses."""

import argparse
from fractions import Fraction
from functools import cache
from itertools import combinations
from pathlib import Path

import numpy as np
from boundary_bundles import train_rows
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from seam_fragments import signature
from train_amount_selector import collect, hit_table, select

PROJECTION = "e57988dff40829e1d7f114e8724ab57e558aec0d980c7f2e9596b69db5915f38"


def partition(support):
    groups = {(k,): s for k, s in support.items()}
    while True:
        pairs = []
        for a, b in combinations(sorted(groups), 2):
            x, y = groups[a], groups[b]
            count = (x & y).bit_count()
            if count >= 32:
                pairs.append((-Fraction(count, (x | y).bit_count()), a, b))
        if not pairs:
            return sorted(groups.items())
        _, a, b = min(pairs)
        groups[tuple(sorted(a + b))] = groups.pop(a) & groups.pop(b)


def solve(records, masks, ids):
    # Reindex each row by its tie preference. Smaller indices win.
    order = []
    cols = []
    for r, row in zip(records, masks, strict=True):
        vals = r["values"]
        p = sorted(
            range(len(vals)), key=lambda j: (abs(vals[j] - vals[r["middle"]]), vals[j])
        )
        order.append(p)
        cols.append([ids & row[j] for j in p])
    counts = [[v.bit_count() for v in row] for row in cols]
    marginal = [v.index(max(v)) for v in counts]
    same = ids
    for j, s in enumerate(marginal):
        same &= cols[j][s]

    @cache
    def best(i, alive):
        if i == len(cols):
            return (-alive.bit_count(), 0, ())
        options = sorted(range(len(cols[i])), key=lambda s: (-counts[i][s], s))
        seen = set()
        incumbent = None
        for s in options:
            keep = alive & cols[i][s]
            if keep in seen or (incumbent and keep.bit_count() < -incumbent[0]):
                continue
            seen.add(keep)
            t, c, z = best(i + 1, keep)
            result = t, c - counts[i][s], (s, *z)
            if incumbent is None or result < incumbent:
                incumbent = result
        return incumbent

    neg, _, joint = best(0, ids)
    best.cache_clear()
    if -neg < same.bit_count() or (
        -neg == same.bit_count() and list(joint) != marginal
    ):
        raise ValueError("Lost marginal optimum")

    def decode(v):
        return [p[j] for p, j in zip(order, v, strict=True)]

    return {
        "n": ids.bit_count(),
        "marginal": decode(marginal),
        "coincident": decode(joint),
        "baseline": same.bit_count(),
        "optimum": -neg,
    }


def encode(rows, r):
    ids, logs, size = zip(*rows, strict=True)
    z, mid, h = hit_table(r["types"][r["pos"]], logs, size)
    if not (
        len(set(ids)) == len(ids) == r["n"]
        and z == r["values"]
        and mid == r["middle"]
        and h.sum(0).tolist() == r["hits"]
    ):
        raise ValueError("Changed training evidence")
    bits = [1 << int(i) for i in ids]
    return sum(bits), [sum(bits[j] for j in np.flatnonzero(col)) for col in h.T]


def run(data, paired, root, first):
    private(root)
    pred = root / "number_projection"
    m, pi = inputs(pred, "all", "apply_amount_selector")
    fit = root / "number_fit"
    q = read(fit / "protocol.json")
    if not (
        digest(pred / "all/done.json") == PROJECTION
        and m["fit"] == digest(fit / "all/done.json")
        and q["data"] == digest(data / "protocol.json")
        and q["paired"] == m["paired"]
        and digest(data / "program.npy")
        == read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Changed sources")
    records = read(fit / "all/done.json")["records"]
    keys, vocab, y, offsets = train_rows(data, paired, q, 10000)
    with np.load(data / "shapes.npz", allow_pickle=False) as a:
        cases = collect(
            keys,
            vocab,
            y.numpy(),
            offsets,
            a["steps"],
            a["values"],
            np.load(data / "program.npy", allow_pickle=False),
        )

    @cache
    def field(j):
        r = records[j]
        return encode(cases[r["h"], tuple(r["types"]), r["pos"]], r)

    @cache
    def opt(group, mask):
        return solve([records[j] for j in group], [field(j)[1] for j in group], mask)

    rows = []
    for i in PILOT if first else range(1, 501):
        p = checked(pred, pi, i)
        inds = {}
        for x in p["detail"].values():
            j = x["field"]
            f = select(records[j], records[j]["hits"])
            if j in inds or f != x["evidence"]["frequency"]["choice"]:
                raise ValueError("Frequency changed")
            inds[j] = f
        groups = []
        for group, mask in partition({j: field(j)[0] for j in inds}):
            groups.append(
                {
                    "fields": list(group),
                    "frequency": [inds[j] for j in group],
                    **opt(group, mask),
                }
            )
        rows.append({"rank": i, "input": pi[f"case_{i:03d}.json"], "groups": groups})
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **m["helpers"],
            **signature(
                ("apply_amount_selector", "train_amount_selector", "boundary_bundles")
            ),
        },
        "plan": digest(Path("docs/coincident-amounts.md")),
        "projection": PROJECTION,
        "fit": m["fit"],
    }
    seal(root / "coincident_choices", meta, rows, first)
    print("distinct groups", opt.cache_info().currsize)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
