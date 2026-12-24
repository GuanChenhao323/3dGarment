from experiments.structure import fixed_program_bound as m


def test_intersect():
    a = (100, 100)
    b = (85, 105)
    g = ["gather", None, None, 1.15]
    h = ["gather", None, None, 1.02]
    for o in (g, h):
        assert m.fits(a, b, [o])
    assert not m.fits(a, b, [g, h])
    assert m.fits(a, (97, 97), [["seam_equal"]])
    assert m.fits((110, 110), a, [["ease", None, None, 0.1]])
    assert not m.fits(a, (110, 110), [["ease", None, None, 0.1]])


def test_splice():
    good = {"role": 1, "correct": 1, "possible": 1}
    bad = {"role": 1, "correct": 0, "possible": 0}
    z = m.aggregate(
        [
            {"states": [good, bad], "reference": 1},
            {"states": [bad, good], "reference": 1},
        ]
    )
    assert z["select"] and z["numbers"] and not z["whole"]
    assert m.stage(z) == "correct"
