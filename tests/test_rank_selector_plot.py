from xml.etree import ElementTree as ET

from paper.plot_rank_selector import HERE, draw, read


def test_bound_and_changes():
    s = (HERE / "rank_selector.svg").read_text(encoding="utf8")
    assert s == draw()
    counts = {r["policy"]: int(r["named"]) for r in read("rank_selector")}
    limit = next(int(r["named"]) for r in read("rank_donors") if r["policy"] == "all16")
    bars = [
        r for r in ET.fromstring(s).findall(".//{*}rect") if r.attrib.get("y") == "83"
    ]
    plus = next(
        int(r["higher"])
        for r in read("rank_selector_pairs")
        if (r["metric"], r["policy"], r["control"]) == ("named", "common", "source")
    )
    assert len(bars) == limit - counts["source"] == 32
    assert sum(r.attrib["fill"] == "#007669" for r in bars) == plus == 5
