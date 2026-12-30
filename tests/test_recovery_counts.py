from xml.etree import ElementTree

from paper.plot_recovery_counts import HERE, draw


def test_recovery_panel():
    data = draw()
    assert data == (HERE / "recovery_counts.svg").read_text(encoding="utf8")
    root = ElementTree.fromstring(data)
    assert sum(r.get("height") == "22" for r in root.findall("{*}rect")) == 42 * 5
    assert "Only the first row is autonomous" in data
