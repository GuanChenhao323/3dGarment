import pytest

from experiments.structure import contact_value_support as m


def test_interpolated_and_observed_values():
    key = ("a", "b", 0, 1, 1)
    bank = [(key, [[1, 1.0, 2]])]
    src = {(key, 1): [0.0, 2.0]}

    def values(w):
        return [row[1] for row in m.expand(bank, src, w)[0][1]]

    assert values(1) == [1.0] and values(3) == [0.5, 1.0, 1.5]
    assert values(0) == [0.0, 1.0, 2.0]
    assert set(values(7)) <= set(values(15))
    with pytest.raises(ValueError):
        m.expand(bank, {(key, 1): [0.0, 3.0]}, 1)


def test_monotonicity_is_per_design():
    samples = {w: {("a", "b"): [2, 0]} for w in m.WIDTHS}
    assert len(m.summarize(samples)) == 5
    samples[3]["a", "b"] = [1, 1]
    with pytest.raises(ValueError):
        m.summarize(samples)


def test_support_reports():
    from tests.test_plan_evidence_tables import read

    inventory = {r["method"]: r for r in read("contact_inventory")}
    bounds = read("contact_type_bounds")
    assert len(bounds) == 9 and all(
        r["minimum"] == r["maximum"] and r["necessary"] == r["possible"] for r in bounds
    )
    assert sum(r["minimum"] for r in bounds[:6]) == inventory["keep"]["address_errors"]
    for r in bounds[6:]:
        assert r["minimum"] == sum(
            u["minimum"]
            for u in bounds[:6]
            if r["predicted"] in (u["predicted"], u["target"])
        )
    scores = {(r["pool"], r["menu"]): r for r in read("contact_type_support")}
    assert len(scores) == 8
    for p, b in inventory.items():
        prev = None
        for name in m.s.METHODS:
            r = scores[p, name]
            assert r["n"] == 42 and r["ordered"] == b["ordered"]
            assert r["full"] <= r["direction"] <= r["kind"] <= r["ordered"]
            assert r["full_errors"] >= r["direction_errors"] >= r["kind_errors"]
            if prev:
                for k in ("kind", "direction", "full"):
                    assert r[k] >= prev[k] and r[k + "_errors"] <= prev[k + "_errors"]
            else:
                assert (
                    r["kind"] == b["address"]
                    and r["kind_errors"] == b["address_errors"]
                )
            prev = r
    values = {
        (r["pool"], r["menu"], r["width"]): r for r in read("contact_value_support")
    }
    assert len(values) == 20
    for p in inventory:
        for name in ("exact", "flag"):
            base = scores[p, name]
            prev = base
            for w in m.WIDTHS:
                now = values[p, name, w]
                if w == 1:
                    assert (now["full"], now["errors"]) == (
                        base["full"],
                        base["full_errors"],
                    )
                if w:
                    assert now["full"] >= prev["full"] and now["errors"] <= prev.get(
                        "errors", base["full_errors"]
                    )
                assert now["gains"] == now["full"] - base["full"] >= 0
                assert (
                    now["full"] <= base["direction"]
                    and now["errors"] >= base["direction_errors"]
                )
                assert now["full"] <= values[p, "flag", w]["full"]
                prev = now


def test_allocation_audit_and_figure():
    from xml.etree import ElementTree

    from experiments.structure.plot_substitutions import ROOT, figure
    from tests.test_plan_evidence_tables import read

    star = next(r for r in read("substitute_order") if r["method"] == "star")
    for r in read("substitute_audit_novel"):
        for k in ("graph", "oriented", "exact", "kind", "common"):
            assert r["keep_" + k] >= star[k]
        assert r["retained"] == 64 * 42 and r["omitted"] <= r["new_candidates"]
    svg = figure()
    ElementTree.fromstring(svg)
    assert (ROOT / "paper" / "contact_substitutions.svg").read_text(
        encoding="utf8"
    ) == svg
