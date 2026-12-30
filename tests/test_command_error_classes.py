from itertools import permutations

from experiments.structure import command_error_classes as exp


def parts(labels):
    out = []
    for label in labels:
        a, b = ("a", 0), ("b", 0)
        op = (label, True, 1.4, 100)
        rev = (label, False, 1.4, 100)
        out.append({a: (a, b, (1, 0), op), b: (b, a, (1, 0), rev)})
    return out


def test_swap_components_and_disallow_many_to_one():
    a = parts(["ease", "seam_equal", "ease"])
    b = parts(["seam_equal", "ease", "seam_equal"])
    z = exp.classify(a, b)
    assert z["forced"] == ["ease_to_equal"]
    assert z["alone"] == {"ease_to_equal": 1}
    assert exp.classify(a, a[::-1])["full"]
    assert not exp.classify(a, b[:2])["signed"]


def test_every_allowed_type_subset_against_permutations():
    labels = ["ease", "seam_equal", "gather", "ease"]
    targets = ["seam_equal", "gather", "gather", "seam_equal"]
    opt = exp.costs(parts(labels), parts(targets))
    for allowed in range(1 << 6):
        best = exp.INF
        for p in permutations(targets):
            names = [
                exp.LABEL[x] + "_to_" + exp.LABEL[y]
                for x, y in zip(labels, p, strict=True)
                if x != y
            ]
            if all(exp.BITS[k] & allowed for k in names):
                best = min(best, len(names))
        assert opt(allowed) == best


def test_amount_and_role():
    assert (
        exp.error(("ease", False, 0.04, None), ("ease", True, 0.04, 100)) == "ease_side"
    )
    assert (
        exp.error(("gather", True, 1.2, None), ("gather", True, 1.3, 100))
        == "gather_value"
    )
    assert exp.error(("ease", False, 0.04, None), ("ease", False, 0.05, 100)) is None
    assert (
        exp.error(("seam_equal", False, None, None), ("seam_equal", True, None, 100))
        is None
    )
