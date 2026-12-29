from xml.etree import ElementTree

from experiments.structure.plot_crossed_gains import TARGET, plot


def test_published_figure_matches_table():
    xml = plot()
    assert xml == TARGET.read_text(encoding="utf8")
    root = ElementTree.fromstring(xml)
    assert root.attrib["viewBox"] == "0 0 1000 390"
    labels = [el.text for el in root.iter() if el.tag.endswith("}text")]
    assert all(
        v in labels for v in ("+190", "+150", "+43", "+28", "+56", "+45", "-19", "-33")
    )
