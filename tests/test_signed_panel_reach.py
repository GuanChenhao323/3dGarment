from types import SimpleNamespace

from experiments.structure import signed_panel_reach as s


def test_donor_transfer():
    a, b, x, y = [(k, 0) for k in "abxy"]
    p = SimpleNamespace(stitches=[SimpleNamespace(a=a, b=b)])
    assert s.transfer(p, {(x, y): ("gather", y, 1.4, 100)}, {a: x, b: y}) == [
        ["gather", b, a, 1.4]
    ]
    assert s.transfer(p, {(x, y): ("seam_equal", x, None, 100)}, {a: x, b: y}) == [
        ["seam_equal", a, b]
    ]


def test_decisions():
    def row(t):
        return {
            "trial": t,
            "plans": dict.fromkeys(("length0", "length10", "both0", "both10"), t),
        }

    a = row({"raw": 1, "generated": 1, "supplied": 0, "complete": 1, "same": 0})
    b = row({"raw": 1, "generated": 0, "failed": "numerical"})
    r = s.summarize([a, b])
    assert r["priority"] == "assignment" and r["pass_same"] == 0 and r["complete"] == 1
    assert r["failed"] == r["supplied_loss"] == r["supplied_gain"] == 1
    assert s.summarize([a, row(None)])["priority"] == "geometry"
    assert s.summarize([a, b, b])["priority"] == "execution"
