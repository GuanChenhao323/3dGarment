from experiments.structure import height_common_maps as m
from tests.test_height_pipeline import gather_case


def test_relaxation_uses_the_delivered_lengths_and_own_check():
    s = (("a", 0), ("b", 0))
    t = (("x", 0), ("y", 0))
    truth = {t: ("gather", t[1], 1.1, 100)}
    good = {s: ["gather", s[1], s[0], 1.1]}
    wrong = {s: ["seam_equal", *s]}
    ok = {s[0]: 100, s[1]: 110}
    bad = {s[0]: 100, s[1]: 118}
    assert m.mask(s, t, truth, [good, wrong], [ok, ok]) == 5
    assert m.mask(s, t, truth, [good, good], [bad, None]) == 3
    assert m.mask(s, t, truth, [good, good], [ok, ok]) == 15
    assert m.mask(s, t[::-1], truth, [good, good], [ok, ok]) == 0


def test_new_witness_cannot_override_numerical_error():
    s = (("a", 0), ("b", 0))
    t = (("x", 0), ("y", 0))
    truth = {t: ("ease", t[0], 0.06, 200)}
    good = {s: ["ease", *s, 0.05]}
    wrong = {s: ["ease", *s, 0.02]}
    ok = {s[0]: 100, s[1]: 100}
    assert m.mask(s, t, truth, [good, wrong], [ok, ok]) == 5


def test_real_projection_and_assignment():
    hist, entry, ref = gather_case(1)
    obj = entry["drawing"]["geometry"]
    plan = {
        "stitches": obj["stitches"],
        "operations": entry["rules"]["height_predicted"],
        "mode": [0],
    }
    links, ops, lengths, states, n = m.replay(entry, plan)
    assert n == 2 and hist["predicted"]["joint"] == 1
    assert states == {"predicted": "ok", "mode": "ok"}
    truth = m.expected(*m.reference(ref))
    w = m.maps.search(links, truth, lambda a, b: m.mask(a, b, truth, ops, lengths))
    assert "length_and_advantage" in w and "mode" not in w
