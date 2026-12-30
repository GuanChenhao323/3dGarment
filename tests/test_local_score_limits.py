from xml.etree import ElementTree

from paper.plot_local_score_limits import HERE, draw


def test_graph_ceiling():
    s = draw()
    assert (HERE / "local_score_limits.svg").read_text(encoding="utf8") == s
    root = ElementTree.fromstring(s)
    assert len([r for r in root.findall("{*}rect") if r.get("height") == "27"]) == 39
    assert all(f">{k}/42<" in s for k in (10, 11, 19))
    assert "recovered 7/42" in s
