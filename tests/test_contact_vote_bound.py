from xml.etree import ElementTree

import pytest

from paper import plot_contact_vote_bound as figure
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


def test_bound_requires_correct_initial_graphs(monkeypatch):
    read = figure.counts

    def changed(name, arm):
        row = read(name, arm)
        if name == "contact_vote_paths":
            row["initial_correct"] += 1
        return row

    monkeypatch.setattr(figure, "counts", changed)
    with pytest.raises(ValueError, match="fresh audit"):
        draw()
