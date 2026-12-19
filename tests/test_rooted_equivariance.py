"""Property checks for the two directions of a topology-only stitch query."""

import random

from fit_rooted_reader import Sewing
from ordered_symmetry import component


def synthetic(seed):
    rng = random.Random(seed)
    sizes = [rng.randrange(3, 8) for _ in range(rng.randrange(1, 7))]
    ports = [(str(i), j) for i, n in enumerate(sizes) for j in range(n)]
    rng.shuffle(ports)
    num = rng.randrange(1, len(ports) // 2 + 1)
    stitches = [[ports[2 * i], ports[2 * i + 1], rng.randrange(2)] for i in range(num)]
    return {
        "panels": [{"name": str(i), "edges": [0] * n} for i, n in enumerate(sizes)],
        "stitches": stitches,
    }


def test_random_sewing_invariance_and_tie_witnesses():
    for seed in range(80):
        obj = synthetic(seed)
        old = Sewing(obj)
        nxt = {(k, j): (k, (j + 1) % n) for k, n in old.size.items() for j in range(n)}
        mate = {p: q for p, (q, _) in old.mate.items()}
        attrs = {
            p: (old.mate[p][1] if p in mate else None, None, None, None, 1.0)
            for p in nxt
        }
        rng = random.Random(seed + 80)
        ids = list(old.size)
        rng.shuffle(ids)
        aliases = {k: f"panel_{i}" for i, k in enumerate(ids)}
        shifts = {k: rng.randrange(n) for k, n in old.size.items()}
        changed = {
            p: (aliases[p[0]], (p[1] + shifts[p[0]]) % old.size[p[0]]) for p in nxt
        }
        new = Sewing(
            {
                "panels": [
                    {"name": aliases[k], "edges": [0] * old.size[k]} for k in ids
                ],
                "stitches": [
                    [changed[b], changed[a], flip]
                    for a, b, flip in reversed(obj["stitches"])
                ],
            }
        )
        for (a, b), x, y in zip(
            old.pairs, old.signatures(), reversed(list(new.signatures())), strict=True
        ):
            assert old.trace(a) == new.trace(changed[a])
            assert old.trace(b) == new.trace(changed[b])
            for z, w in zip(x, y, strict=True):
                assert z[0] == w[0] and z[2] == w[2] and (z[2] or z[1] != w[1])
            assert x[0][2] == component(nxt, mate, attrs, [a, b], [b, a])["flip"]
