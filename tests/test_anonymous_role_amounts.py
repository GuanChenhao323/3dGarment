from anonymous_role_amounts import keys, propose


def test_donor_first_word_ignores_names_and_partner_order():
    obj = {
        "meta": {},
        "panels": [{"name": n, "edges": [0] * 3, "verts": [0] * 3} for n in ("a", "b")],
        "stitches": [[["a", 0], ["b", 1], 1], [["a", 1], ["a", 2], 0]],
    }
    x = ["ease", 0, 0.03]
    y = ["gather", 0, 1.3]
    a = list(keys(obj, [x, y]))
    obj["stitches"][0][:2] = obj["stitches"][0][:2][::-1]
    b = list(keys(obj, [["ease", 1, 0.04], y]))
    assert a == b
    c = list(keys(obj, [["ease", 1, 0.04], 0]))
    assert c[0][0] != a[0][0] and c[0][1:] == a[0][1:]
    v = propose(
        {(2, "ease"): (0.1, 0.2), (1, a[0][1]): (0.3, 0.4)}, obj, [["ease", 1, 0.04], 0]
    )
    assert v["context"] == [["ease", 1, 0.3], 0]
    assert v["median"] == [["ease", 1, 0.4], 0] and v["support"] == {"shape": 1}
