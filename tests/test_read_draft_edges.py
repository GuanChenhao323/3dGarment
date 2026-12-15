from read_draft_edges import index_edges


def test_slot_order_and_donor_are_preserved():
    a = {"name": "a", "edges": [0] * 4}
    b = {"name": "b", "edges": [0] * 3}
    # Deliberately reverse the panel order, serialize the self stitch first
    # and give the other two stitches opposite donor directions.
    v = {
        "panels": [b, a],
        "stitches": [
            [["a", 3], ["a", 2], 1],
            [["b", 1], ["a", 1], 0],
            [["a", 0], ["b", 2], 1],
        ],
    }
    assert index_edges(v, {"a": 1}) == ("unknown_slot", None)
    status, ((edges, links, _), order) = index_edges(v, {"a": 5, "b": 7})
    assert status == "ok"
    for (left, right, flip), j in zip(v["stitches"], order, strict=True):
        for k, (p, t) in enumerate((left, right)):
            e = edges[links[j, k]]
            assert (e[0], e[1], e[3]) == ({"a": 5, "b": 7}[p], t, 1 + 2 * k + flip)
    v["stitches"][0][0][1] = 0
    assert index_edges(v, {"a": 5, "b": 7}) == ("unsupported", None)
