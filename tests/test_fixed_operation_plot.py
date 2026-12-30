from xml.etree import ElementTree

from paper.plot_fixed_operation import HERE, draw


def test_paired_seam_figure():
    data = draw()
    assert (HERE / "fixed_operation.svg").read_text(encoding="utf8") == data
    texts = [e.text for e in ElementTree.fromstring(data).findall(".//{*}text")]
    assert [x for x in texts if x.startswith(("+", "-"))] == [
        "-38",
        "-45",
        "-14",
        "+21",
        "+19",
        "+17",
        "+46",
        "-34",
        "-10",
    ]
