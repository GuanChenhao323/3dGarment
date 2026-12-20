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


def test_regions_against_exhaustive_relabelling():
    from itertools import product

    from audit_ordered_instructions import match

    # A four-panel ring admits rotations which move an interface to a
    # different edge. Compare the oracle with explicit command substitution.
    data = ({p: 3 for p in range(4)}, [((i, 0), ((i + 1) % 4, 1), 1) for i in range(4)])
    ports = {u for a, b, _ in data[1][2:] for u in (a, b)}
    types = (0, ["gather", 0, 1.2], ["gather", 1, 1.2])

    def parts(ops):
        sizes, links = annotated(data, ops=ops)
        # A synthetic reference needs a receiver length for amount checks.
        filled = {p: (q, f, (*op[:3], 100.0)) for p, (q, f, op) in links.items()}
        return rings((sizes, filled), False)

    candidates = {v: parts([types[k] for k in v]) for v in product(range(3), repeat=4)}
    source = (0, 1, 1, 2)
    for target in candidates.values():
        edits = [
            {i for i, (a, b) in enumerate(zip(source, v, strict=True)) if a != b}
            for v, c in candidates.items()
            if match(c, target) >= 3
        ]
        assert repairs(candidates[source], target, ports) == {
            "interface": int(any(change <= {2, 3} for change in edits)),
            "internal": int(any(change <= {0, 1} for change in edits)),
            "errors": min(map(len, edits)),
        }
