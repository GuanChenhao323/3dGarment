"""Recreate the closure figure and verify the claims made beside it."""

from xml.etree import ElementTree as ET

from paper.plot_closure_transfer import OUT, ROOT, read, render


def test_plot_matches_sources():
    svg = render()
    assert svg == OUT.read_text(encoding="utf8")
    labels = [e.text for e in ET.fromstring(svg) if e.tag.endswith("}text")]
    assert "Image only   /   6,452 seams on 301 compatible orders" in labels
    assert "−52 to −38" in labels and "−65 to −62" in labels
    assert "291 to 340" in labels and "175 to 239" in labels
    assert labels[
        labels.index("Signed order") + 1 : labels.index("Signed order") + 3
    ] == ["4", "22"]


def test_manuscript_matches_closure_evidence():
    text = (ROOT / "paper" / "manuscript.md").read_text(encoding="utf8")
    profile = next(
        r
        for r in read("novel_drawings")
        if r["arm"] == "profile" and r["group"] == "all"
    )
    assert [
        int(profile[k]) for k in ("incidence", "oriented", "signed", "verified")
    ] == [36, 22, 2, 0]
    assert "6 to 36 of the 42" in text and "22 correct signed orders" in text
    vals = {r["arm"]: r for r in read("image_closure") if r["group"] == "all"}
    p, q = vals["predicted"], vals["equal"]
    assert f"{q['no_exclusions']} to {p['no_exclusions']} of 500" in text
    assert f"{int(p['seams']):,} comparable seams" in text
    ci = next(
        r
        for r in read("image_closure_clusters")
        if r["key"] == "exact" and r["effect"] == "unblocked"
    )
    assert f"{int(ci['lo_ppm']) / 10000:.2f} to {int(ci['hi_ppm']) / 10000:.2f}" in text
    conf = [
        r
        for r in read("ease_veto_roles")
        if r["group"] == "all" and r["reference"] in ("ease", "seam_equal")
    ]
    f = sum(int(r["gather"]) for r in conf)
    n = f + sum(int(r["ease"]) + int(r["seam_equal"]) for r in conf)
    assert f"repeated {f} of {n} false gathers" in text
