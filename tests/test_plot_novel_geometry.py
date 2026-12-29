from xml.etree import ElementTree

from experiments.structure.plot_novel_geometry import TARGET, render


def test_plot():
    figure = render()
    assert TARGET.read_text(encoding="utf8") == figure
    labels = [
        v.text for v in ElementTree.fromstring(figure).iter() if v.tag.endswith("}text")
    ]
    assert all(s in labels for s in ("36", "17", "3", "5", "10", "7", "33"))
