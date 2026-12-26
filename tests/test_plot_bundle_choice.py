from xml.etree import ElementTree as ET

from experiments.structure.plot_bundle_choice import ROOT, plot


def test_chart():
    text = plot()
    assert len(ET.fromstring(text)) > 0
    assert text == (ROOT / "paper/bundle_choice.svg").read_text(encoding="utf-8")
    assert "−223" in text and "+66" in text


def test_example():
    def acceptable(r):
        return (r * (1 - 3 / 180), r * (1 + 3 / 180))

    assert acceptable(1.2)[1] < acceptable(1.4)[0]
    gather = [0.30, 0.30]
    equal = 1 - sum(gather)
    assert sum(gather) > equal > max(gather)
