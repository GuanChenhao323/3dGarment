from paper.plot_closure_transfer import read


def test_panel_pair_coverage_partitions():
    raw = read("support_coverage")
    assert len(raw) == 4
    groups = {
        r["group"]: {k: int(v) for k, v in r.items() if k != "group"} for r in raw
    }
    for name, n in (
        ("eligible", 177),
        ("positive", 58),
        ("complete", 118),
        ("miss", 59),
    ):
        r = groups[name]
        assert r["n"] == n
        assert r["links"] == r["symmetric"] + r["identical"] + r["eligible_links"]
        assert r["eligible_links"] == r["swap"] + r["tie"] + r["witness"]
        assert 0 <= r["one"] <= r["three"] <= r["eligible_links"]
        assert r["all_one"] <= r["any_one"] <= r["any_three"] <= n
        assert r["all_one"] <= r["all_three"] <= r["any_three"]
        assert r["any_one"] <= r["one"] and r["any_three"] <= r["three"]
    assert groups["positive"]["graph_changed"] == 58
    assert groups["complete"]["graph_changed"] == 0
    for k, v in groups["eligible"].items():
        assert v == groups["complete"][k] + groups["miss"][k]
        assert groups["positive"][k] <= groups["miss"][k]
