from xml.etree import ElementTree

from experiments.structure.plot_corner_outcomes import TARGET, render


def test_figure():
    svg = render()
    assert TARGET.read_text(encoding="utf8") == svg
    labels = [
        v.text for v in ElementTree.fromstring(svg).iter() if v.tag.endswith("}text")
    ]
    assert all(
        x in labels
        for x in ("231", "129", "164", "47", "86 → 60", "96", "0.762 → 0.768")
    )
