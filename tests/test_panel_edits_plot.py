from xml.etree import ElementTree as ET

from paper.plot_panel_edits import HERE, draw


def test_panel_examples_and_scores():
    text = (HERE / "panel_edits.svg").read_text(encoding="utf8")
    assert text == draw()
    root = ET.fromstring(text)
    assert len(root.findall(".//{*}circle")) == 14
    labels = [r.text for r in root.findall(".//{*}text")]
    assert labels.count("Geometry") == labels.count("Program") == 2
