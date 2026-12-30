from xml.etree import ElementTree
from paper.plot_contact_vote_bound import HERE, draw


def test_archived_bound():
    s = draw()
    assert s == (HERE / "contact_vote_bound.svg").read_text(encoding="utf8")
    root = ElementTree.fromstring(s)
    assert len([r for r in root.findall("{*}rect") if r.get("height") == "31"]) == 42
    assert [t.text for t in root.findall("{*}text") if t.get("x") == "935"] == [
        "8/42",
        "10/42",
        "27/42",
    ]
