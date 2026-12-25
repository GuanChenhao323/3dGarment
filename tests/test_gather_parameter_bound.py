from experiments.structure import gather_parameter_bound as study


def seam(r, p, leaf="x"):
    return {
        "source": "direct" if leaf else "unnamed",
        "r": r,
        "y": 200,
        "p": p,
        "leaf": leaf,
    }


def test_rescue_options():
    same = study.compare([seam(1.3, 1.3), seam(1.3, 1.8)])
    assert same["one"] == same["member"] == same["compatible"] == 1
    interior = study.compare([seam(1.3, 1.1), seam(1.3, 1.8)])
    assert interior["member"] == 0 and interior["one"] == 1
    two = study.compare([seam(1.3, 1.1), seam(1.3, 1.8, "y")])
    assert two["several"] == 1 and two["one"] == 0


def test_impossible_tie_and_no_change():
    bad = study.compare([seam(1.2, 1.2), seam(1.8, 1.4)])
    assert bad["conflict"] == bad["free"] == 1 and bad["compatible"] == 0
    keep = study.compare([seam(1.2, 1.2), seam(1.8, 1.8)])
    assert keep["base"] == keep["tied"] == 1 and keep["compatible"] == 0
    assert study.compare([seam(1.8, 1.4, None)])["outside"] == 1
    assert study.compare([seam(4, 1.4)])["range"] == 1
    assert study.interval(4, 0)[1] == 3
    assert study.compare([])["base"] == 1


def test_no_value_based_grouping():
    m = {"lineage": {"design_params": ["s.peak_ruffle"]}, "ruffle": [1.2, 1.0]}
    assert study.provenance(m) == ("direct", "s.peak_ruffle")
    m["declared_via"] = "program_geometry"
    assert study.provenance(m)[0] == "factor"
    assert study.provenance({**m, "sources": ["projection"]}) == ("other", None)
    m["lineage"]["design_params"].append("second")
    assert study.provenance(m) == ("multiple", None)
