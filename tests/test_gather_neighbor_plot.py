from xml.etree import ElementTree

from paper.plot_gather_neighbors import HERE, draw


def test_reference_support():
    data = draw()
    assert (HERE / "gather_neighbors.svg").read_text(encoding="utf8") == data
    texts = [x.text for x in ElementTree.fromstring(data).findall(".//{*}text")]
    assert "No match    1,059" in texts and "Gather    280" in texts
    assert [x for x in texts if x and x.isdigit()] == [
        "91",
        "89",
        "479",
        "169",
        "6",
        "13",
        "0",
        "161",
        "12",
        "21",
    ]
