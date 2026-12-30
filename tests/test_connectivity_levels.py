from experiments.structure.connectivity_levels import FIELDS, Registry, compare


def make(n, pairs):
    sizes = dict.fromkeys(range(n), 5)
    used = dict.fromkeys(sizes, 0)

    def endpoint(p):
        used[p] += 1
        return p, used[p] - 1

    return sizes, [(endpoint(a), endpoint(b), 0) for a, b in pairs]


def test_contacts_self_and_multiplicity():
    reg = Registry()
    ref = make(3, [(0, 1), (1, 0), (0, 0)])
    reg.add(ref)
    for pairs, level in [
        ([], 1),
        ([(1, 2)], 3),
        ([(0, 1), (2, 2)], 3),
        ([(0, 1), (1, 1)], 4),
        ([(1, 2), (2, 1), (1, 1)], 7),
    ]:
        data = reg.keys(make(3, pairs))
        assert sum(compare(reg.keys(ref), data).values()) == level
        assert sum(reg.support(data).values()) == level
    assert not any(reg.support(reg.keys(make(2, [(0, 1)]))).values())


def test_distinguish_contacts_with_same_counts():
    r = Registry()
    path = r.keys(make(4, [(0, 1), (1, 2), (2, 3)]))
    star = r.keys(make(4, [(0, 1), (0, 2), (0, 3)]))
    assert [k for k, v in compare(path, star).items() if v] == list(FIELDS[:2])
