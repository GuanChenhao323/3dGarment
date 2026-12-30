from xml.etree import ElementTree

from experiments.structure.plot_panel_swap import TARGET, render, rows


def test_panel_assignment_plot():
    assert render() == TARGET.read_text(encoding="utf8")
    svg = ElementTree.fromstring(render())
    assert len(svg.findall(".//{*}circle")) == len(rows()) == 8
    for _, _, w, l, d, a, b in rows():
        assert abs((w - l) * 0.2 - d) < 1e-8
        assert -2 <= a <= b <= 3
