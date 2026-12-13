from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from contact_vocabulary import contacts
from score_anonymous_beam import shape
from score_contact_continuations import score, shifted


def test_exact_ignores_flip_and_local_f1():
    t = [OPEN, FREE, FREE, NEXT, CLOSE, FREE, FREE, END]
    g = shape(t)
    h = {k for k, w in contacts(g)}
    assert not score(g, h, [])["valid"]
    t[0] += 1
    v = score(g, h, t)
    assert v["exact"] and v["f1_ppm"] == 1000000
    t.insert(1, FREE)
    v = score(g, h, t)
    assert v["panels"] and not v["exact"] and v["f1_ppm"] == 0


def test_cross_family():
    part = [{"menus": {"image": [i % 7]}, "seen": [i % 7]} for i in range(112)]
    all_shifts, cross = shifted(part, "original", "image")
    assert all_shifts["at_least"] == 15 and all_shifts["actual"] == 112
    assert cross["hi"] == 0 and cross["shifts"] == 96
