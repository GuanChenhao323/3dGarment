from tests.test_degree_forest_tables import records


def test_count_challenge_outcomes():
    rows = records("count_challenge_scores")
    t = {(r["group"], r["method"]): r for r in rows}
    assert len(t) == len(rows) == 24
    for r in rows:
        assert (
            r["n"]
            >= r["valid"]
            >= r["stitches"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["exact"]
            >= r["exact_named"]
        )
        assert r["exact_named"] <= r["named"] <= r["valid"]
        for m in r.keys() - {"group", "method"}:
            assert r[m] <= t[r["group"], "available"][m]
    for r in records("cover_count_scores"):
        if r["method"] == "height":
            a = t[r["group"], "height"]
            assert all(a[m] == r[m] for m in a)
    pairs = records("count_challenge_pairs")
    assert len(pairs) == 224
    for r in pairs:
        g, k, m, c = r["group"], r["method"], r["metric"], r["control"]
        assert t[g, k][m] - t[g, c][m] == r["gain"] - r["loss"]
        assert r["gain"] <= t[g, c]["n"] - t[g, c][m] and r["loss"] <= t[g, c][m]
    q = t["novel", "agree"]["incidence"]
    old = t["novel", "height"]["incidence"]
    gate = {
        "novel": int(
            q >= old + 2
            and q > max(t["novel", k]["incidence"] for k in ("net", "shift"))
        )
    }
    for m in ("incidence", "oriented", "named"):
        gate[m] = int(t["all", "agree"][m] >= t["all", "height"][m])
    gate["advance"] = int(all(gate.values()))
    gate["prioritize_proposals"] = int(t["novel", "available"]["incidence"] < old + 3)
    assert records("count_challenge_gate") == [gate]


def test_count_challenge_conservation():
    rows = records("count_challenge_counts")
    t = {(r["group"], r["method"]): r for r in rows}
    assert len(t) == len(rows) == 20
    for (g, k), r in t.items():
        h = t[g, "height"]
        assert r["selected"] == sum(
            r["focus_" + m] for m in ("fix", "break", "swap", "extra")
        )
        assert r["wrong"] == r["retained"] + r["extra"] + r["missing"]
        assert r["retained_fixed"] == r["retained_other_fixed"] + r["focus_fix"]
        assert r["retained_broken"] == r["retained_other_broken"] + r["focus_break"]
        if r["valid"] == h["valid"]:
            assert r["missing"] == h["missing"]
            for m in ("retained", "extra"):
                assert r[m] == h[m] + r[m + "_broken"] - r[m + "_fixed"]
    for r in records("retained_count_witnesses"):
        if r["prior"] == "all":
            assert r["errors"] == t[r["group"], "height"]["retained"]


def test_count_challenge_decomposition():
    rows = records("count_challenge_terms")
    assert len(rows) == 16
    old = {
        r["group"]: r["prefers_truth"]
        for r in records("cover_count_errors")
        if r["subset"] == "retained" and r["method"] == "local"
    }
    for r in rows:
        assert r["trials"] == r["feasible"] + r["infeasible"] + r["limit"]
        assert r["feasible"] >= r["net_positive"] >= r["two_branches"]
        assert r["feasible"] >= r["graph_gain"] + r["graph_loss"]
        assert abs(r["focal_milli"] + r["other_milli"] - r["net_milli"]) <= 1
        assert (
            abs(
                r["net_milli"]
                + r["mask_milli"]
                + r["own_milli"]
                + r["rest_milli"]
                - r["fine_milli"]
            )
            <= 2
        )
        if r["type"] == "fix":
            assert r["prior_solved"] == old[r["group"]]


def test_figure_compares_each_method_to_height():
    from xml.etree import ElementTree

    from paper.plot_count_challenge import HERE, figure

    svg = figure()
    assert (HERE / "count_challenge.svg").read_bytes() == svg.encode()
    labels = [
        e.text
        for e in ElementTree.fromstring(svg).iter("{http://www.w3.org/2000/svg}text")
    ]
    for r in records("count_challenge_pairs"):
        if (r["group"], r["control"], r["metric"]) != (
            "all",
            "height",
            "incidence",
        ) or r["method"] == "available":
            continue
        pos = labels.index(r["method"].capitalize())
        assert labels[pos + 1 : pos + 3] == [f"{r['loss']} lost", f"{r['gain']} gained"]
