from xml.etree import ElementTree

from experiments.structure.plot_mixture_recovery import TARGET, data, render


def test_rebuild_signed_plot():
    svg = render()
    assert TARGET.read_text(encoding="utf8") == svg
    doc = ElementTree.fromstring(svg)
    assert len([x for x in doc.iter() if x.tag.endswith("}circle")]) == 5
    rows, counts = data()
    assert counts == [177, 115, 38, 48, 122]
    assert rows[2][1:3] == (4, 9)
    for _, hi, lo, t, a, b in rows:
        assert a <= t <= b and abs(t - (hi - lo) / 5) < 1e-6
