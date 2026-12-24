from xml.etree import ElementTree as ET

from paper.plot_boundary_swaps import OUT, ROWS, read, render


def test_boundary_chart():
    svg = render()
    ET.fromstring(svg)
    assert svg == OUT.read_text(encoding="utf8")


def test_paired_swaps():
    rows = {(r["group"], r["mode"]): r for r in read("boundary_swaps")}
    assert len(rows) == 5 * len(ROWS)
    assert int(rows["all", "raw"]["complete"]) == 118
    for (group, _), r in rows.items():
        assert (
            0
            <= int(r["ready"])
            <= int(r["signed"])
            <= int(r["complete"])
            <= int(r["valid"])
            <= int(r["n"])
        )
        assert int(r["ready"]) + int(r["cut_fail"]) <= int(r["valid"])
        if group != "all":
            assert rows[group, "raw"]["complete"] == "0"
    for z in read("boundary_swaps_pairs"):
        a, b = [rows[z["group"], z[k]] for k in ("a", "b")]
        for f in ("ready", "signed", "complete"):
            assert int(a[f]) - int(b[f]) == int(z[f + "_gain"]) - int(z[f + "_loss"])
