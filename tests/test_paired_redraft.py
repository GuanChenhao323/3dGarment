from itertools import product

from select_paired_redraft import choose, prefer


def flags(n):
    return {"usable": n > 0, "accepted": n == 2}


def test_priority_for_all_status_pairs():
    for a, b in product(range(3), repeat=2):
        s = {"a": flags(a), "b": flags(b)}
        assert prefer(s, "a", "b") == ("b" if b > a else "a")
        assert prefer(s, "a", "b", False) == ("b" if not a and b else "a")


def test_frozen_and_reverse_preserve_drawing():
    for a, b, c in product(range(3), repeat=3):
        choices = choose({"G": flags(a), "P": flags(b), "E": flags(c)})
        assert (choices["lookup"] == "G") == (choices["frozen"] == "G")
        assert (choices["native"] == "G") == (choices["reverse"] == "G")
        assert (choices["lookup_alt"] == "G") == (a > b)
        assert (choices["native_alt"] == "G") == (a > c)


def test_no_reference_features():
    s = {k: flags(1) for k in "GPE"}
    old = choose(s)
    s["P"].update(complete=True, verified=True)
    s["E"].update(complete=True, verified=True)
    assert old == choose(s)
    assert old["lookup"] == old["native"] == "G"
