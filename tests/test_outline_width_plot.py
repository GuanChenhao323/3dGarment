from xml.etree import ElementTree

from paper.plot_outline_width import HERE, draw


def test_shape_figure():
    data = draw()
    assert (HERE / "outline_width.svg").read_text(encoding="utf8") == data
    root = ElementTree.fromstring(data)
    assert len(root.findall(".//{*}polygon")) == 3
    assert data.count(">23/") == 2 and ">17/24<" in data and ">15/26<" in data
