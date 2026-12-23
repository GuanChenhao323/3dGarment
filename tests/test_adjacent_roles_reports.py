"""Check the original reader and all paired changes on the exact frozen layouts."""

from tests.test_boundary_beam_reports import read
from tests.test_ring_credit_reports import cells


def test_paired_layouts():
    ref = cells("split_assembly")
    r = read("adjacent_roles")
    data = {(x["subset"], x["layout"], x["method"]): x for x in r}
    assert len(data) == len(r) == 90
    prior = {"flat": "flat16", "reserve": "reserve4x4", "star": "star4x4"}
    for (tag, layout, m), v in data.items():
        sub = layout.removesuffix("_first")
        p = ref[tag, prior[sub]]
        prefix = "first_" if sub != layout else ""
        assert p["n"] == v["n"] and p[prefix + "exact"] == v["exact"]
        assert (
            int(v["n"])
            >= int(v["exact"])
            >= int(v["kind"])
            >= int(v["direction"])
            >= int(v["amount"])
        )
        if m == "original":
            assert v["changed"] == "0"
            assert all(p[prefix + k] == v[k] for k in ("direction", "amount"))
        if prefix:
            assert all(
                int(v[k]) <= int(data[tag, sub, m][k])
                for k in ("kind", "direction", "amount", "changed")
            )
    paired = read("adjacent_roles_pairs")
    assert (
        len(paired)
        == len({(v["subset"], v["layout"], v["control"], v["metric"]) for v in paired})
        == 225
    )
    for v in paired:
        a, b = [
            int(data[v["subset"], v["layout"], m][v["metric"]])
            for m in ("adjacent", v["control"])
        ]
        assert a - b == int(v["gain"]) - int(v["loss"])
        assert abs(float(v["delta_ppm"]) - (a - b) * 1e6 / int(v["n"])) <= 0.51

    def n(method, k="kind", t="flat_first"):
        return int(data["all", t, method][k])

    gate = read("adjacent_roles_gate")[0]
    types = n("adjacent") >= n("original") + 5 and n("adjacent") > max(
        n("size"), n("address")
    )
    image = n("adjacent") > max(n("structure"), n("shift"))
    retained = all(
        n("adjacent", k, t) >= n("original", k, t)
        for k in ("direction", "amount")
        for t in ("flat_first", "star_first")
    )
    assert gate == {
        "types": str(int(types)),
        "image": str(int(image)),
        "preserved": str(int(retained)),
        "draw": str(
            int(
                types
                and retained
                and n("adjacent", "amount") >= n("original", "amount") + 3
            )
        ),
    }
