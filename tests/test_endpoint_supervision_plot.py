from xml.etree import ElementTree as ET

from paper.plot_endpoint_supervision import HERE, contrasts, draw


def test_program_intervals():
    t = contrasts()
    assert len(t) == 18
    for v in t.values():
        assert v["groups"] == 325
        assert v["lo"] <= v["delta"] <= v["hi"]
        assert v["delta"] == 2000 * (v["higher"] - v["lower"])
    s = (HERE / "endpoint_supervision.svg").read_text(encoding="utf8")
    assert s == draw()
    assert len(ET.fromstring(s).findall(".//{*}circle")) == len(t)
