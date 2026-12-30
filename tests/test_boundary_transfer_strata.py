from experiments.structure.boundary_transfer_strata import within


def record(group, e, v):
    return {"group": group, "exact": e, "a": v}


def test_equal_weight_per_contour():
    rows = [
        record("a", 1, 1),
        record("a", 0, 0),
        record("b", 0, 1),
        record("outside", 1, 0),
    ]
    rows.extend(record("b", 1, 0) for _ in range(10))
    v = within(rows, "a")
    assert v["groups"] == 2
    assert v["better"] == v["worse"] == 1
    assert v["exact"] == 11 and v["sewn"] == 2 and v["gap_ppm"] == 0
    assert within([rows[0]], "a")["groups"] == 0


def test_strict_threshold():
    rows = [record(i, e, int(i == 0 and e)) for i in range(10) for e in range(2)]
    assert within(rows, "a")["advance"] == 0
    rows.append(record(1, 1, 1))
    assert within(rows, "a")["advance"] == 1
