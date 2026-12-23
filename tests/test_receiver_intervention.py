import random

from experiments.structure import receiver_intervention as s


def test_hide_both_amount_and_receiver():
    a = {("p", 0): (("q", 1), 0, ("gather", True, 2.0, 200.0))}
    b = {("p", 0): (("q", 1), 0, ("gather", True, 1.3, 120.0))}
    assert s.mask(({}, a)) == s.mask(({}, b))
    assert a != b


def test_rotating_changes_lookup_only():
    obs = [(3, 1.2, 10.0 * (i + 1)) for i in range(128)]
    assert s.closest(obs, 10, False) == obs[:64]
    assert s.closest(obs, 10, True) == obs[64:]
    obs = [(1, i / 1000, 150) for i in range(100)]
    assert s.closest(obs, 150, True) == obs[:64]


def test_frequency_with_length_specific_tolerance():
    rng = random.Random(1223)
    for c in (1, 2, 3, 4):
        nums = [(0 if c < 3 else 1) + i / 100 for i in range(1, 30)]
        orig = nums[14]
        for _ in range(10):
            obs = [
                (c, rng.choice(nums), rng.choice([12.0, 90.0, 200.0, 300.0]))
                for i in range(80)
            ]
            counts = {
                v: sum(s.src.search.accepts(z, (c, v)) for z in obs) for v in nums
            }

            def key(v, d=counts, o=orig):
                return (-d[v], v != o, abs(v - o), v)

            assert s.vote(obs, nums, orig) == min(nums, key=key)


def test_intervention_decisions():
    a = {
        "original": 2,
        "frequency": 6,
        "rotated": 6,
        "receiver": 7,
        "gather": 5,
        "ease": 10,
    }
    assert s.gate(a, a) == {"advance": 1, "priority": "ease"}
    assert s.gate(a, {**a, "gather": 11, "receiver": 1}) == {
        "advance": 0,
        "priority": "none",
    }
    assert not s.gate({**a, "frequency": 7}, a)["advance"]
