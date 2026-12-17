import itertools

import numpy as np
from anonymous_cover import STAGES, witness
from boundary_bundles import compile_actions
from check_slot_incidence import signature_key
from propose_bundle_graphs import Search
from score_anonymous_beam import shape
from score_prefix_beam import compare


def small():
    keys = [("a",), ("b",), ("c",), ("a", "a"), ("a", "b")]
    vocab = [
        [(), (1, 1, 1, 1), (1, 1, 0, 0), (0, 0, 1, 1)],
        [(), (1, 1, 0)],
        [(), (0, 0, 0)],
        [(), ((0, 1, 2),)],
        [(), ((2, 0, 3), (3, 1, 0)), ((0, 0, 1), (1, 1, 1))],
    ]
    return Search(keys, vocab)


def target():
    return {"z": 4, "f": 3, "q": 3}, [
        (("z", 1), ("z", 2), 0),
        (("f", 2), ("z", 3), 1),
        (("z", 0), ("f", 0), 0),
    ]


def test_rotation_renaming_parallel_loop_isolate():
    s = small()
    keep = np.array([1, 5, 7, 9, 11])
    assert witness(s, keep, target(), "exact")["status"] == "feasible"
    a, b = target()
    b[-1] = (*b[-1][:2], 1)
    assert witness(s, keep, (a, b), "exact")["status"] == "infeasible"
    assert witness(s, keep, (a, b), "incidence")["status"] == "feasible"


def test_match_exhaustive_across_sparse_menus():
    search = small()
    other = (
        {"x": 4, "y": 3, "w": 3},
        [(("x", 0), ("x", 1), 1), (("y", 0), ("y", 1), 1)],
    )
    s = ({"x": 4, "y": 3}, [(("x", 2), ("y", 1), 1), (("y", 0), ("x", 3), 1)])
    for excluded in (set(), {9}, {5}, {11, 6}, {11, 12}, {1, 2}):
        keep = [z for z in search.ind if z not in excluded]
        groups = [
            [opt for i, opt in enumerate(choices) if start + i in keep]
            for choices, start in zip(search.vocab, search.offsets[:-1], strict=True)
        ]
        valid = []
        for v in itertools.product(*groups):
            try:
                a = compile_actions(dict(zip(search.keys, v, strict=True)))
            except ValueError:
                continue
            valid.append(shape(a))
        for t in (target(), other, s):
            expected = set()
            for item in valid:
                levels = compare(item, t)
                levels["degrees"] = int(signature_key(item) == signature_key(t))
                expected.update(k for k in STAGES if levels[k])
            for k in STAGES:
                r = witness(search, keep, t, k)
                assert r["status"] == ("feasible" if k in expected else "infeasible")
