from xml.etree import ElementTree

from experiments.structure.plot_layout_exchange import TARGET, plot


def test_layout_figure():
    svg = plot()
    assert svg == TARGET.read_text(encoding="utf8")
    root = ElementTree.fromstring(svg)
    labels = [t.text for t in root.iter() if t.tag.endswith("}text")]
    assert "+3.65  [+1.63, +5.71]" in labels
    assert "+1.60  [-0.23, +3.45]" in labels
    assert "+19.93  [+16.38, +23.26]" in labels
