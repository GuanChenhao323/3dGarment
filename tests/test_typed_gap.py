import pytest
from audit_typed_gap import bound
from compare_visible_repairs import pair


def ask(links, ref, sizes, ops=None):
    inv = {u: u for a, b in ref for u in (a, b)}
    return bound(
        (sizes, [(a, b, 1) for a, b in links]),
        ops or [0] * len(links),
        {pair(a, b): ("seam_equal", a, None, 100) for a, b in ref},
        inv,
    )


def test_loop_rotations():
    edges = [(("a", 0), ("a", 1))]
    sizes = {"a": 5}
    z = ask(edges, [(("a", 4), ("a", 0))], sizes)
    assert z["shift"] == z["full"] == 1
    z = ask(edges, [(("a", 0), ("a", 2))], sizes)
    assert z["arbitrary"] and not z["cyclic"]


def test_exchange_and_command():
    links = [(("a", 0), ("a", 1))]
    ref = [(("b", 1), ("b", 2))]
    z = ask(links, ref, {"a": 4, "b": 4}, [["ease", 0, 0.05]])
    assert z["exchange"] and z["cyclic"] and not z["shift"] and not z["kind"]
    assert not ask(links, ref, {"a": 3, "b": 4})["arbitrary"]


def test_one_exchange_insufficient():
    z = ask(
        [(("a", 0), ("a", 1)), (("b", 1), ("b", 2))],
        [(("c", 0), ("c", 1)), (("d", 1), ("d", 2))],
        dict.fromkeys("abcd", 4),
    )
    assert z["cyclic"] and not z["exchange"]


def test_missing_edge_and_ambiguous_inverse():
    a, b = ("x", 1), ("x", 2)
    truth = {(a, b): ("ease", b, 0.05, 100)}
    args = (({"x": 4}, [(a, b, 0)]), [["ease", 1, 0.05]], truth)
    assert not bound(*args, {a: a})["preimage"]
    with pytest.raises(ValueError):
        bound(*args, {a: a, b: a})
    assert bound(*args, {a: a, b: b})["full"]
    assert not bound(*args, {a: b, b: a})["side"]


def test_permutations_against_exhaustive_search():
    import itertools
    import random

    rng = random.Random(1212)
    names = "abc"
    sizes = dict.fromkeys(names, 3)
    vertices = list(itertools.product(names, range(3)))
    rotations = {(0, 1, 2), (1, 2, 0), (2, 0, 1)}
    for trial in range(12):
        rng.shuffle(vertices)
        links = [(vertices[i], vertices[i + 1]) for i in range(0, 8, 2)]
        required = {}
        for p in itertools.permutations(names):
            distance = sum(a != b for a, b in zip(names, p, strict=True))
            for choices in itertools.product(
                itertools.permutations(range(3)), repeat=3
            ):
                lut = {
                    (a, i): (b, j)
                    for a, b, rot in zip(names, p, choices, strict=True)
                    for i, j in enumerate(rot)
                }
                image = frozenset(pair(lut[x], lut[y]) for x, y in links)
                stage = 1
                if all(x in rotations for x in choices):
                    stage = 4 if not distance else 3 if distance == 2 else 2
                required[image] = max(required.get(image, 0), stage)
        rng.shuffle(vertices)
        options = list(required)
        samples = [rng.choice(options) for _ in range(4)]
        samples.append(
            frozenset(pair(vertices[i], vertices[i + 1]) for i in range(0, 8, 2))
        )
        for case in samples:
            z = ask(links, case, sizes)
            assert [z[k] for k in ("arbitrary", "cyclic", "exchange", "shift")] == [
                int(required.get(case, 0) >= i) for i in range(1, 5)
            ], trial
