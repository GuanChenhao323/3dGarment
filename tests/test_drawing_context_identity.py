from drawing_context_identity import CLOSE, OPEN, local, panel_keys, projected, stage


def test_serialization_and_partner_order():
    good = {"exact": 1, "oriented": 1, "incidence": 1}
    assert stage([OPEN, CLOSE], [OPEN, CLOSE], good) == "identical"
    assert stage([OPEN + 2, CLOSE], [OPEN, CLOSE], good) == "operand"
    assert stage([OPEN + 1, CLOSE], [OPEN, CLOSE], good) == "serialization"
    assert stage([OPEN, CLOSE + 2], [OPEN, CLOSE], good) == "serialization"


def test_local_context_includes_operand_and_partner():
    names = [["a"], ["b"], ["a", "b"]]
    vocab = [
        [[], [1, 0, 0]],
        [[], [1, 0, 0]],
        [[], [[0, 0, 0]], [[0, 0, 2]], [[0, 0, 1]]],
    ]
    x, y, z = [panel_keys(projected(names, vocab, [1, 1, k])) for k in (1, 2, 3)]
    assert local(x, x)["local"] == 2
    for v in (y, z):
        assert local(x, v)["masks"] == 2 and not local(x, v)["local"]
    assert local(x, {"a": x["a"]})["names"] == 0


def test_published_counts():
    import csv
    from pathlib import Path

    def read(name):
        with (Path("reports") / (name + ".csv")).open(newline="") as f:
            return [
                {k: int(v) if v.isdigit() else v for k, v in r.items()}
                for r in csv.DictReader(f)
            ]

    rows = read("drawing_context_stages")
    assert len(rows) == 78
    for b in read("single_draft_scores"):
        if b["method"] == "shift":
            continue
        selected = [
            r
            for r in rows
            if r["method"] == b["method"] and r["subset"] == b["support"]
        ]
        assert len(selected) == 6
        for k in ("n", "complete", "verified", "joint", "full_rule", "t1_fail", "over"):
            assert sum(r[k] for r in selected) == b[k]
        for r in selected:
            assert (
                r["local"]
                <= r["masks"]
                <= r["common"]
                <= min(r["target"], r["predicted"])
            )
        assert sum(r["n"] for r in selected[-3:]) == b["exact"]
    g = [r for r in rows if (r["method"], r["subset"]) == ("program", "graph_gain")]
    (gate,) = read("drawing_context_gate")
    assert gate["miss"] == sum(r["n"] - r["complete"] for r in g) == 13
    assert gate["identical"] == g[-1]["n"] - g[-1]["complete"]
    assert gate["geometry"] == int(gate["identical"] * 2 >= gate["miss"])
