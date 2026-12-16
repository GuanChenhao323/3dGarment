from itertools import product

import numpy as np
from boundary_bundles import compile_actions
from constrain_stitch_total import force, restricted, total
from propose_bundle_graphs import Search


def test_count_constraint_matches_exhaustive_oracle():
    keys = [("a",), ("b",), ("a", "a"), ("a", "b")]
    vocab = [
        [(), (1, 0, 0), (1, 1, 0), (1, 1, 1)],
        [(), (1, 0, 0), (1, 1, 0)],
        [(), ((0, 1, 0),), ((1, 2, 1),)],
        [(), ((0, 0, 0),), ((0, 0, 1), (1, 1, 1))],
    ]
    s = Search(keys, vocab)
    dec = restricted(s)
    rng = np.random.default_rng(944)
    for scale in (0.05, 1, 50):
        z = scale * rng.normal(size=len(s.ind))
        base = s.decode(z)["joint"]
        candidates = {}
        for picks in product(*(range(len(v)) for v in vocab)):
            sel = {k: v[i] for k, v, i in zip(keys, vocab, picks, strict=True)}
            try:
                compile_actions(sel)
            except ValueError:
                continue
            count = sum(len(v) for k, v in sel.items() if len(k) == 2)
            candidates.setdefault(count, []).append(
                (-z[s.offsets[:-1] + picks].sum(), picks)
            )
        assert set(candidates) == {1, 2}
        for k, options in candidates.items():
            p = force(s, dec, z, base, k)
            assert total(p) == k
            assert tuple(p["picks"]) == min(options)[1]
        assert force(s, dec, z, base, 3) == {"error": "exhausted"}
        assert force(s, dec, z, base, total(base))["actions"] == base["actions"]
        assert s.decode(z)["joint"] == base
