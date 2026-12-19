import itertools
import math

import numpy as np
from audit_ordered_instructions import annotated, levels, rings
from audit_realized_graphs import named
from boundary_bundles import compile_actions
from compare_visible_repairs import pair
from decode_boundary_bundles import Decoder
from dictionary_support import Samples
from dictionary_support import test_support as expand_support
from ordered_dictionary import Library, analyze
from plan_typed_links import attach


def library():
    keys = [("a",), ("b",), ("c",), ("a", "a"), ("a", "b")]
    vocab = [
        [(), (1, 1, 0), (1, 1, 1, 1)],
        [(), (1, 1, 0), (1, 1, 0, 0)],
        [(), (0, 0, 0)],
        [(), ((2, 3, 3),)],
        [(), ((0, 0, 2), (1, 1, 1)), ((0, 1, 0), (1, 0, 1))],
    ]
    dec = Decoder(keys, vocab)
    bank = [[] for _ in dec.ind]
    bank[-4] = [[[0], [0.0], 3]]
    bank[-2] = [[[6, 5], [math.log(1.5), math.log(1.5)], 3], [[0, 0], [0.0, 0.0], 1]]
    bank[-1] = [[[0, 0], [0.0, 0.0], 1]]
    return Library(dec, bank)


def brute(lib, tgt):
    truth = rings(tgt, False), rings(tgt, True)
    best = dict.fromkeys(("identity", "exact", "sewn"), 0)
    d = lib.dec
    options = [
        [
            (j, h)
            for j in range(len(v))
            for h in range(max(1, len(lib.bank[d.offsets[i] + j])))
        ]
        for i, v in enumerate(d.vocab)
    ]
    for group in itertools.product(*options):
        z = np.zeros(lib.offsets[-1])
        picked = {}
        for g, (j, h) in enumerate(group):
            z[lib.offsets[d.offsets[g] + j] + h] = 1.0
            picked[d.keys[g]] = d.vocab[g][j]
        try:
            actions = compile_actions(picked)
        except ValueError:
            continue
        v = attach(d, {"actions": actions, "picks": [j for j, _ in group]}, lib.bank, z)
        predicted = annotated(named(v), ops=v["operations"])
        check = levels(predicted, truth)
        for k in best:
            best[k] = max(best[k], check[k])
    return best


def target(
    x=1.5,
    y=1.5,
    rename=False,
    rotation=0,
    n=3,
    loop=False,
    flip=False,
    reverse=False,
    isolated=False,
):
    a, b = ("x", "w") if rename else ("a", "b")
    size = 4 if loop else n
    sizes = {a: size, b: n}

    def pos(i):
        return (a, (i + rotation) % size)

    links = [(pos(0), (b, 0), int(flip)), (pos(1), (b, 1), 1)]
    truth = {
        pair(*e[:2]): ("gather", e[int(reverse)], v, 200)
        for e, v in zip(links, (x, y), strict=True)
    }
    if loop:
        links.append((pos(2), pos(3), 1))
        truth[pair(pos(2), pos(3))] = ("seam_equal", pos(2), None, 200)
    if isolated:
        sizes["c"] = 3
    return annotated((sizes, links), truth=truth)


def test_search_matches_exhaustive_decoding():
    lib = library()
    for tgt in (
        target(),
        target(loop=True, isolated=True),
        target(rename=True, rotation=1),
        target(reverse=True),
        target(x=1.25),
        target(n=5),
        target(flip=True),
    ):
        expected = brute(lib, tgt)
        assert {k: r["level"] for k, r in analyze(lib, tgt).items()} == expected
    assert analyze(lib, target())["identity"]["level"] == 4
    assert analyze(lib, target(n=5))["sewn"]["level"] == 4


def test_distinguish_whole_training_values_from_individual_values():
    lib = library()
    col = len(lib.bank) - 2
    cases = [(i, [math.log(v), math.log(v)]) for i, v in enumerate((1.2, 1.5, 1.8))]
    samples = {(col, 0): Samples(lib.bank[col][0], cases)}
    for x, y, result in ((1.2, 1.2, 3), (1.2, 1.8, 2), (1.3, 1.7, 1), (2.0, 1.2, 0)):
        t = target(x=x, y=y)
        assert analyze(lib, t)["identity"]["level"] == 3
        value = expand_support(
            lib, t, (rings(t, False), rings(t, True)), "identity", samples
        )
        assert value["level"] == result


def test_full_dictionary_bounds_and_directions():
    from tests.test_plan_evidence_tables import read

    a, b = [
        {(x["support"], x["mode"]): x for x in read(f)}
        for f in ("typed_vocabulary_limit", "typed_dictionary_numbers")
    ]
    assert set(a) == set(b) and len(a) == 15
    for key, r in a.items():
        s = b[key]
        assert r["n"] == s["n"]
        assert r["unknown"] == s["unknown"] == 0
        assert (
            r["n"] >= r["structure"] >= r["kind"] >= r["side"] >= r["full"] >= r["open"]
        )
        assert (
            r["side"]
            == s["roles"]
            >= s["range"]
            >= s["slot"]
            >= s["vector"]
            >= s["median"]
            == r["full"]
        )
        for d, fields in (
            (a, ("structure", "kind", "side", "full")),
            (b, ("range", "slot", "vector", "median")),
        ):
            for f in fields:
                assert (
                    d[key[0], "identity"][f]
                    <= d[key[0], "exact"][f]
                    <= d[key[0], "sewn"][f]
                )
    novel = b["novel", "sewn"]
    assert novel["vector"] - novel["median"] >= (novel["roles"] - novel["median"]) / 2
