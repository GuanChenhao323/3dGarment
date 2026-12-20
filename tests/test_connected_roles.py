from audit_ordered_instructions import annotated, rings
from grade_connected_readers import hybrids, repairs


def test_oracle_location():
    data = (
        {"p": 3, "q": 4, "r": 5},
        [(("p", 0), ("q", 0), 0), (("q", 1), ("r", 0), 0)],
    )

    def parts(ops):
        return rings(annotated(data, ops=ops), False)

    z = parts([0, 0])
    gather = ["gather", 1, 1.1]
    ports = {("q", 1), ("r", 0)}
    assert repairs(z, parts([0, gather]), ports) == {
        "interface": 1,
        "internal": 0,
        "errors": 1,
    }
    assert repairs(z, parts([gather, 0]), ports) == {
        "interface": 0,
        "internal": 1,
        "errors": 1,
    }
    assert repairs(z, parts([gather, gather]), ports) == {
        "interface": 0,
        "internal": 0,
        "errors": 2,
    }
    assert (
        repairs(parts([0, gather]), parts([0, ["gather", 0, 1.1]]), ports)["errors"]
        == 1
    )


def test_hybrid_endpoints():
    ops = {"copy": [0, 1, 2], "shape": [3, 4, 5]}
    assert hybrids(ops, 0)["internal"] == ops["shape"]
    assert hybrids(ops, 0)["interface"] == ops["copy"]
    assert hybrids(ops, 2)["internal"] == [3, 1, 2]
    assert hybrids(ops, 2)["interface"] == [0, 4, 5]
