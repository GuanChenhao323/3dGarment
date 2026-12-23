"""Reconcile the number of available commands and the error partition."""

from tests.test_boundary_beam_reports import read


def test_oracle():
    ref = {(z["subset"], z["layout"], z["method"]): z for z in read("role_tree")}
    all_rows = read("reader_overlap")
    cells = {(z["subset"], z["layout"], z["method"]): z for z in all_rows}
    assert len(cells) == len(all_rows) == 30
    for (tag, p, m), z in cells.items():
        for k in ("kind", "direction", "amount"):
            if m in ("direct", "tree"):
                assert z[k] == ref[tag, p, m][k]
            if m == "list":
                assert int(z[k]) >= max(
                    int(ref[tag, p, r][k])
                    for r in ("tree", "type", "three", "direct", "pooled")
                )
            if m == "seam":
                assert p == "supplied" and int(z[k]) >= int(cells[tag, p, "list"][k])
        assert int(z["n"]) >= int(z["kind"]) >= int(z["direction"]) >= int(z["amount"])
    pairs = read("reader_overlap_pairs")
    assert len(pairs) == 81
    for v in pairs:
        a, b = [
            int(cells[v["subset"], v["layout"], v[k]][v["metric"]])
            for k in ("method", "control")
        ]
        assert a - b == int(v["gain"]) >= 0
    for p in ("flat", "star"):
        assert cells["all", p, "direct"]["amount"] == cells["all", p, "list"]["amount"]
    for z in read("reader_overlap_errors"):
        t = z["subset"]
        masks = [int(z[f"mask{i}"]) for i in range(8)]
        assert sum(masks) == int(z["n"])
        assert masks[0] == int(cells[t, "supplied", z["method"]]["kind"])
        assert sum(masks[1:]) == int(z["fail"])
        assert sum(masks[i] for i in (3, 5, 6, 7)) == int(z["multi_class"])
        assert int(z["sole_flip"]) <= masks[2]
        assert int(z["sole_flip"]) + int(z["flip_and_false_slack"]) <= int(z["flip"])
        assert int(z["n"]) - int(z["missed_by_all"]) == int(
            cells[t, "supplied", "seam"]["kind"]
        )
        if t == "novel" and z["method"] == "tree":
            assert int(z["missed_by_all"]) == 33 and int(z["sole_flip"]) == 3
