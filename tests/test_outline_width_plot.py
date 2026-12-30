from xml.etree import ElementTree

from paper.plot_outline_width import HERE, draw
from tests.test_degree_forest_tables import records


def test_shape_figure():
    data = draw()
    assert (HERE / "outline_width.svg").read_text(encoding="utf8") == data
    root = ElementTree.fromstring(data)
    assert len(root.findall(".//{*}polygon")) == 3
    assert data.count(">23/") == 2 and ">17/24<" in data and ">15/26<" in data


def test_joint_exclusion_in_article():
    [row] = [
        r
        for r in records("outline_width_pairs")
        if (r["group"], r["mm"], r["mode"]) == ("novel", 10, "scale")
    ]
    text = (HERE / "manuscript.md").read_text(encoding="utf8")
    assert (row["n"], row["both_valid"]) == (42, 34)
    assert (
        f"On {row['union_blocked']} of the {row['both_wrong']} designs, [directional widths]"
        in text
    )
