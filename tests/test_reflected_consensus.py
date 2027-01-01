from experiments.structure.reflected_consensus import choices


def construct(x, y, p=0.9, q=0.8, f=1):
    sizes = dict.fromkeys("abcd", 5)
    links = [["a", "d"], ["b", "c"]]
    a = (("a", 0), ("b", 1), 1, x)
    b = (("c", 3), ("d", 4), f, y)
    return choices(sizes, links, [b, a], {a[:3]: p, b[:3]: q})


def test_confidence_and_donor_after_reversal():
    x = ["gather", 0, 1.25]
    y = ["gather", 1, 1.5]
    z = construct(x, y)["options"][0]
    assert z["numeric"] == 1 and z["first"] == z["confidence"] == [
        x,
        ["gather", 1, 1.25],
    ]
    assert z["midpoint"] == [["gather", 0, 1.375], ["gather", 1, 1.375]]
    assert construct(x, y, 0.6, 0.8)["options"][0]["confidence"] == z["second"]
    assert construct(x, y, 0.8, 0.8)["options"][0]["confidence"] == z["midpoint"]
    assert construct(x, y, f=0) == {"eligible": 0, "options": []}
    assert construct(x, ["gather", 1, 1.2500001]) == {"eligible": 1, "options": []}


def test_discrete_conflict():
    x = ["gather", 0, 1.25]
    t = construct(0, x, 0.7, 0.7)["options"][0]
    assert (
        t["numeric"] == 0 and t["first"] == [0, 0] and t["confidence"] == t["original"]
    )
    assert t["second"] == [["gather", 1, 1.25], x]
