from xml.etree import ElementTree as ET

from paper.plot_fidelity_survival import HERE, draw


def test_survival_figure():
    s = (HERE / "fidelity_survival.svg").read_text(encoding="utf8")
    assert s == draw()
    root = ET.fromstring(s)
    assert len(root.findall(".//{*}rect")) == 109
    assert "−3 to +28" in s and "−9 to +11" in s and "0 to +6" in s
