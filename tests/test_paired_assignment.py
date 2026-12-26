"""Exhaustive independent check of shared map witnesses on small multigraphs."""

from itertools import permutations, product
from random import Random

import pytest

from experiments.structure import paired_assignment as p


def brute(source, target, test):
    if not source or len(source) != len(target):
        return set()
    out = set()
    for assignment in permutations(target):
        for flips in product((0, 1), repeat=len(source)):
            endpoints = []
            bits = 15
            for s, t, flip in zip(source, assignment, flips, strict=True):
                if flip:
                    t = t[::-1]
                endpoints.extend(zip(s, t, strict=True))
                bits &= test(s, t)
            if any(
                (a[0] == b[0]) != (x[0] == y[0])
                for (a, x), (b, y) in product(endpoints, repeat=2)
            ):
                continue
            out.add("graph")
            for k, (need, miss) in p.ASK.items():
                if bits & need == need and (miss == 0 or bits & miss == 0):
                    out.add(k)
    return out


def edges(pattern):
    return [
        tuple(sorted(((a, 2 * i), (b, 2 * i + 1)))) for i, (a, b) in enumerate(pattern)
    ]


def test_self_join_must_share_endpoint_orientation():
    s, t = edges(["aa"]), edges(["zz"])
    out = p.search(s, t, lambda a, b: 5 if b == t[0] else 10)
    assert {
        "height_only",
        "mode_only",
        "height_length_only",
        "mode_length_only",
    } <= out.keys()
    assert "both" not in out and "both_length" not in out


def test_shared_witness_against_all_permutations():
    rng = Random(1212)
    for pattern in (
        ["aa", "aa"],
        ["ab", "ab", "bc"],
        ["ab", "ac", "ad", "aa"],
        ["ab", "ab", "ac", "ac"],
        ["ab", "cd", "aa", "cc"],
        ["ab", "bc", "ca", "cd"],
    ):
        s = edges(pattern)
        t = edges(
            [v.translate(str.maketrans("abcd", "zyxw")) for v in reversed(pattern)]
        )
        for _ in range(12):
            masks = {
                (a, b): rng.choice([0, 1, 2, 3, 5, 7, 10, 11, 15])
                for a in s
                for v in t
                for b in (v, v[::-1])
            }

            def test(x, y, masks=masks):
                return masks[x, y]

            assert set(p.search(s, t, test)) == brute(s, t, test)


def test_no_compatible_graph_and_invalid_assignment():
    a = edges(["ab", "ac"])
    b = edges(["ab", "cd"])
    assert not p.search(a, b, lambda x, y: 15)
    assert not p.search(a, b[:1], lambda x, y: 15)
    with pytest.raises(ValueError, match="two images"):
        p.verify(a, b, dict(zip(a, b, strict=True)), lambda x, y: 15)
    with pytest.raises(ValueError, match="Repeated"):
        p.search([a[0], a[0]], b, lambda x, y: 15)
