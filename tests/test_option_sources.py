from itertools import combinations, product

import numpy as np
from audit_ordered_instructions import annotated, match, rings
from boundary_bundles import compile_actions
from decode_boundary_bundles import Decoder
from draw_port_components import footprint
from option_distance import Model, prepare
from option_sources import solve, switches
from ordered_dictionary import Library
from score_anonymous_beam import shape


def fixture():
    keys = [("a",), ("b",), ("c",), ("a", "a"), ("b", "b"), ("c", "c")]
    vocab = [[(), (1, 1, 0)]] * 3 + [
        [(), ((0, 1, 0),)],
        [(), ((0, 1, 1),)],
        [(), ((0, 1, 0),)],
    ]
    dec = Decoder(keys, vocab)
    bank = [[] for _ in dec.groups]
    for j in (7, 9, 11):
        bank[j] = [([0], [0.0], 1)]
    plans = []
    for bits in product((0, 1), repeat=3):
        if not any(bits):
            continue
        ids = dec.offsets[:-1] + (bits + bits)
        act = compile_actions(
            {k: v[i] for k, v, i in zip(keys, vocab, bits + bits, strict=True)}
        )
        shape0 = shape(act)
        t = annotated(shape0, ops=[0] * len(shape0[1]))
        plans.append((ids, t, rings(t, True)))
    return Library(dec, bank), plans


def test_all_source_subsets_and_absence():
    lib, plans = fixture()
    bank = np.stack([z[0] for z in plans])
    outcomes = set()
    for _, t, ref in plans:
        model = Model(lib, prepare(lib, t), 1)
        truth = rings(t, False), ref
        for pool in ([1, 3], [0, 1, 3], [2], []):
            for anchor in (0, 6):
                menu = np.isin(lib.dec.ind, bank[anchor])
                result = solve(model, truth, menu, bank, np.array(pool, dtype=int))
                possible = []
                for n in range(len(pool) + 1):
                    for subset in combinations(pool, n):
                        choices = menu | np.isin(
                            lib.dec.ind, bank[list(subset)].flatten()
                        )
                        if any(
                            choices[ids].all() and match(rr, ref) == 4
                            for ids, _, rr in plans
                        ):
                            possible.append(n)
                k = None if result is None else result["n"]
                assert k == min(possible, default=None)
                outcomes.add(k)
    assert {0, 1, 2, None} <= outcomes


def test_parallel_independent_switches():
    lib, plans = fixture()
    bank = np.stack([z[0] for z in plans])
    menu = np.isin(lib.dec.ind, bank[0])
    info = switches(lib.dec, footprint(lib.dec), bank[:1], bank[-1], menu, bank)
    assert info["box"]
    assert [p["outside"] for p in info["parts"]] == [2, 2]
    assert all(p["direct"] and p["support"] for p in info["parts"])
    info = switches(lib.dec, footprint(lib.dec), bank[:1], bank[1], menu, bank)
    assert not info["box"] and sum(p["direct"] for p in info["parts"]) == 1


def test_per_group_bound_against_exhaustive_scores():
    from check_borrow_obstruction import Problem

    lib, plans = fixture()
    s = lib.dec
    rng = np.random.default_rng(54)
    observed = set()
    for anchor in (0, 6):
        rival = plans[anchor][0]
        menu = np.isin(s.ind, rival)
        for sources in ((1, 3), (3, 5), (0, 2)):
            rows = np.stack([plans[j][0] for j in sources])
            for _, t, ref in plans:
                reachable = [
                    ids
                    for ids, _, other in plans
                    if match(other, ref) == 4
                    and any((menu[ids] | (ids == row)).all() for row in rows)
                ]
                if not reachable:
                    continue
                model = Model(lib, prepare(lib, t), 1)
                problem = Problem(model, (rings(t, False), ref), menu, rows)
                q, f = rng.random((2, len(s.groups)))
                a = q - q[rival[s.groups]]
                b = f - f[rival[s.groups]]
                test = problem.maximize(np.maximum(a, b))
                best = max(
                    np.where(mask, a[ids], b[ids]).sum()
                    for ids in reachable
                    for mask in product((0, 1), repeat=len(s.keys))
                )
                assert abs(test["achieved"] - best) < 1e-7
                assert best <= test["upper"] < best + 2e-5
                assert test["excluded"] == int(best < -1.1e-4)
                observed.add(test["excluded"])
    assert observed == {0, 1}
