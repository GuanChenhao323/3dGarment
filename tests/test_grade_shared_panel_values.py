from experiments.structure import grade_shared_panel_values as g


def test_uses_reference_only_for_matching_kind():
    a, b = ("A", 1), ("B", 1)
    x, y = ("A", 5), ("B", 2)
    labels = {g.draw.pair(x, y): ("ease", y, 0.04, 120)}
    t = [{"source": "gt_match", "gt": [x, y]}]

    def apply(op):
        return g.ceiling(labels, [op], [[0.01, 0.045, 0.1]], [(a, b, 0)], t)

    assert apply(["ease", a, b, 0.12]) == [0.045]
    assert apply(["gather", a, b, 1.2]) == [1.2]
    assert apply(["seam_equal", a, b]) == [None]
