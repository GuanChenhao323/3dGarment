"""Enumerate small covers independently of the experimental optimizer."""

from itertools import product

import numpy as np

from experiments.structure.reflection_decoder import dec, formulate, resolved


def test_every_link_switch_on_tiny_covers():
    # Include both loops and cross-panel stitches. The second bit of each
    # packed flag denotes serialization order, not flip.
    keys = [("a",), ("b",), ("a", "a"), ("b", "b"), ("a", "b")]
    masks = [(), (1, 1, 0), (0, 1, 1), (1, 0, 0), (0, 0, 1), (1, 0, 1)]
    loops = [(), ((0, 1, 0),), ((1, 2, 2),), ((1, 2, 1),)]
    joins = [
        (),
        ((0, 2, 0),),
        ((0, 0, 0),),
        ((2, 0, 1),),
        ((0, 0, 0), (2, 2, 2)),
        ((0, 0, 0), (2, 2, 1)),
    ]
    vocab = [masks, masks, loops, loops, joins]
    search = dec.Search(keys, vocab)
    rules = [("a", "b", 3)]
    matrices = {m: formulate(search, rules, m) for m in ("size", "mask", "joint")}
    counts = {m: 0 for m in matrices}
    tested = 0
    for picks in product(*[range(len(v)) for v in vocab]):
        choices = np.zeros(len(search.ind))
        choices[search.offsets[:-1] + picks] = 1
        slack = search.A @ choices
        if np.any(slack < search.lo) or np.any(slack > search.hi):
            continue
        sizes = {k[0]: 3 for k, p in zip(keys[:2], picks[:2], strict=True) if p}
        seams = [
            ((x, i), (y, j), f % 2)
            for (x, y), v, p in zip(keys[2:], vocab[2:], picks[2:], strict=True)
            for i, j, f in v[p]
        ]
        for active in range(2):
            for m, (A, lo, hi) in matrices.items():
                bits = np.r_[
                    choices,
                    active,
                    int("a" in sizes) - active,
                    int("b" in sizes) - active,
                ]
                y = A @ bits
                feasible = bool(
                    np.all(bits >= 0) and np.all(y >= lo) and np.all(y <= hi)
                )
                expected = not active or (
                    len(sizes) == 2 and resolved(sizes, seams, rules, [0], m) == 0
                )
                assert feasible == expected
                counts[m] += int(feasible)
            tested += 1
    assert tested >= 20 and counts["size"] > counts["mask"] > counts["joint"]
