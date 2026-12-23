"""Verify class-specific denominators, exclusive stages and paired differences."""

from tests.test_boundary_beam_reports import read
from tests.test_ring_credit_reports import cells


def test_supplied_tables():
    data = cells("supplied_roles")
    confusion = read("supplied_roles_confusion")
    groups = {(r["subset"], r["method"], r["truth"]): r for r in confusion}
    assert len(data) == 18 and len(confusion) == len(groups) == 54
    for (t, m), r in data.items():
        assert int(r["n"]) == sum(
            int(r[k])
            for k in ("unknown", "wrong_kind", "wrong_side", "wrong_value", "pass")
        )
        assert r["amount"] == r["pass"]
        for prefix in ("", "anon_"):
            assert (
                int(r["n"])
                >= int(r[prefix + "kind"])
                >= int(r[prefix + "direction"])
                >= int(r[prefix + "amount"])
            )
        assert all(
            int(r[k]) <= int(r["anon_" + k]) for k in ("kind", "direction", "amount")
        )
        total = 0
        for k in ("seam_equal", "ease", "gather"):
            v = groups[t, m, k]
            assert all(
                v[field] == groups[t, "original", k][field]
                for field in ("seams", "present", "unsupported", "missing")
            )
            assert int(v["seams"]) == sum(
                int(v[c]) for c in ("seam_equal", "ease", "gather")
            )
            assert int(v[k]) >= int(v["direction"]) >= int(v["amount"])
            assert int(v["errors"]) <= int(v["present"]) <= int(r["n"])
            total += int(v["errors"])
        assert int(r["n"]) - int(r["kind"]) <= total
    pairs = read("supplied_roles_pairs")
    assert (
        len(pairs)
        == len({(v["subset"], v["control"], v["metric"]) for v in pairs})
        == 90
    )
    for v in pairs:
        a, b = [
            int(data[v["subset"], m][v["metric"]]) for m in ("adjacent", v["control"])
        ]
        assert a - b == int(v["gain"]) - int(v["loss"])

    assert all(v["missing"] == v["unsupported"] == "0" for v in confusion)
    assert (
        sum(
            int(v["seams"])
            for v in confusion
            if v["subset"] == "all" and v["method"] == "adjacent"
        )
        == 14266
    )
    assert groups["novel", "adjacent", "ease"]["gather"] == "59"
    assert groups["novel", "adjacent", "gather"]["amount"] == "103"
    assert data["novel", "adjacent"]["wrong_kind"] == "34"
    assert data["all", "adjacent"]["kind"] == "305"


def test_figure():
    from xml.etree import ElementTree

    from experiments.structure.plot_supplied_roles import ROOT, figure

    doc = figure()
    assert (ROOT / "paper" / "supplied_roles.svg").read_text(encoding="utf8") == doc
    assert ElementTree.fromstring(doc).tag.endswith("svg")
    assert "48.4%" in doc and "103 / 518" in doc
