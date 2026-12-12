from align_training_contexts import bind, cyclic, eligible, tally


def test_cyclic_direction_swap_and_tie():
    a = {"name": "a", "verts": [[0, 0], [3, 0], [0, 2]]}
    b = {"name": "b", "verts": [[0, 0], [9, 0], [9, 7], [0, 5]]}
    ref = {"panels": [a, b], "stitches": [[["a", 0], ["b", 1], 1]]}
    new = {"name": "z", "verts": [[4, 3], [1, 5], [1, 3]]}
    pred = {"panels": [b, new], "stitches": [[["b", 1], ["z", 2], 1]]}
    assert bind(pred, ref, cyclic(pred, ref)) == [[0, 0, 1]]
    pred["stitches"][0][2] = 0
    assert not bind(pred, ref, cyclic(pred, ref))
    ref["panels"].append(dict(a, name="duplicate"))
    assert ("z", 2) not in cyclic(pred, ref)


def test_changed_context_gate():
    row = {
        "status": "ok",
        "same": False,
        "predicted": 120,
        "pairs": [[j, j, 0] for j in range(100)],
    }
    row["audit"] = row["pairs"][:95] + [[96, 96, 1]]
    v = tally([row, dict(row, same=True)])
    assert eligible(v) and v["changed_conflict"] == 1 and v["changed_unsupported"] == 4
    assert not eligible(tally([dict(row, same=True)]))
