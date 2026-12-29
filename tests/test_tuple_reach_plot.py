from xml.etree import ElementTree

from experiments.structure.plot_tuple_reach import TARGET, render


def test_coverage_figure():
    s = render()
    assert TARGET.read_text(encoding="utf8") == s
    doc = ElementTree.fromstring(s)
    numbers = [
        int(t.text) for t in doc.iter() if t.tag.endswith("}text") and t.text.isdigit()
    ]
    assert numbers == [42, 12, 11, 9, 2, 1, 0, 20, 40, 60, 80, 73, 29, 7]
