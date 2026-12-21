from score_rule_recovery import pair

from experiments.structure import port_capacity as m


def data():
    g = {
        "panels": [
            {"name": p, "edges": [["line"]] * n} for p, n in (("a", 4), ("b", 2))
        ],
        "stitches": [
            [["b", 0], ["a", 2], 0],
            [["a", 0], ["b", 1], 1],
            [["a", 3], ["a", 1], 0],
        ],
        "relations": [["gather", 0, 1.3], 0, ["ease", 1, 0.15]],
    }
    panels, k = m.model.extract(g)
    raw = {opt: [0] for opt in panels.items()}
    bank = {key: (c, {c: t}) for key, c, t in k}
    links = [(("x", 1), ("z", 1), 0), (("z", 3), ("x", 0), 1), (("z", 2), ("z", 0), 0)]

    def target(ratio):
        truth = {
            pair(a, b): (kind, donor, t, 200)
            for (a, b, _), (kind, donor, t) in zip(
                links,
                [
                    ("gather", ("x", 1), ratio),
                    ("seam_equal", ("x", 0), None),
                    ("ease", ("z", 0), 0.15),
                ],
                strict=True,
            )
        }
        return m.annotated(({"x": 2, "z": 4}, links), truth=truth)

    return raw, bank, target


def test_shift_and_rename_even_on_self_joins():
    raw, bank, target = data()
    for typed in (False, True):
        index = m.index(raw, typed)
        assert m.certify(target(1.3), bank, index, typed, 4)["supported"] == 1
        assert m.certify(target(1.6), bank, index, typed, 4)["supported"] == 0
        assert m.certify(target(1.6), bank, index, typed, 3)["supported"] == 1


def test_conflicting_peer_and_no_free_slot():
    raw, bank, target = data()
    v = m.domain(target(1.3), bank, m.index(raw, True), True, 4)
    assert m.search(v, 0)[0] == -1
    assert m.search({**v, "third": [("b", (), 0, {"third": "b"}, {})]})[0] == 0
    changed = {
        p: [(*a[:4], {k: ("changed",) for k in a[4]}) for a in rows]
        if p == "z"
        else rows
        for p, rows in v.items()
    }
    assert m.search(changed)[0] == 0
