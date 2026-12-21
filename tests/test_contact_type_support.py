from experiments.structure import contact_type_support as s
from tests.test_contact_inventory import pieces


def test_reverse_options():
    bank = s.menus(
        [
            (("a", "b", 1, 2, 3), [(1, 0.15, 7)]),
            (("a", "b", 1, 3, 3), [(0, 0.0, 1)]),
            (("a", "b", 1, 3, 2), [(3, 0.25, 1)]),
        ]
    )
    assert {v[0] for v in bank[("b", 2), ("a", 1), 1]} == {"ease"}
    assert {v[0] for v in bank["b", "a", 1]} == {"ease", "seam_equal"}
    assert {v[0] for v in bank["b", "a"]} == {"ease", "seam_equal", "gather"}


def test_can_choose_operations_at_seams():
    pred = pieces("abbc", [0, 0, 0])
    target = pieces("xyyz", [0, 0, 1])
    options = {u: [data[3]] for a in pred for u, data in a.items() if data[1]}
    assert s.costs(pred, target, options)["kind"] == 1
    for u, values in options.items():
        values.append(("ease", u[0] == "a", 1.05, None))
    assert s.costs(pred, target, options)["kind"] == 0
