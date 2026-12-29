from xml.etree import ElementTree

from experiments.structure.plot_incident import TARGET, observations, render


def test_paired_figure():
    svg = render()
    assert TARGET.read_text(encoding="utf8") == svg
    doc = ElementTree.fromstring(svg)
    assert len([v for v in doc.iter() if v.tag.endswith("}circle")]) == 11
    for title, _, rows in observations():
        assert title in svg
        for _, r in rows:
            assert int(r["groups"]) == 325 and int(r["lo"]) <= int(r["hi"])
