import numpy as np
from audit_matched_switches import contrast, gate, heldout, summary


def test_exact_context_and_duplicate_weight():
    bank = np.array(
        [[a, c, a] for c in range(4) for a in (0, 1)]
        + [[0, 2, 0], [1, 6, 1], [1, 2, 0]]
    )
    # Both matched sides in contexts 0 and 1 must be removed.
    # Context 6 is available only in the unmatched control.
    x = np.array([[100], [0], [1], [2], [2], [8], [5], [9], [4], [50], [-100]], float)
    r = contrast(bank, x, np.array([[7], [1]]), bank[0], bank[3], np.array([0, 2]))
    assert r["contexts"] == [[[4, 8], [5]], [[6], [7]]]
    assert r["shared"] == 4 and r["before"] == r["after"] == 5
    assert r["matched"] == (7 - 4) ** 2 - (7 - 8.5) ** 2 > 0 and r["rotated"] < 0
    assert (
        np.isclose(r["unmatched"], (7 - 11 / 3) ** 2 - (7 - 67 / 3) ** 2)
        and r["unmatched"] < 0
    )
    assert r["accuracy"] == 1


def test_held_out_balanced_both_sides():
    rng = np.random.default_rng(73)
    a, b = rng.normal(size=(2, 7, 4))
    scores = []
    for i in range(7):
        l, r = [np.delete(v, i, axis=0).mean(0) for v in (a, b)]
        scores.extend(
            [
                np.linalg.norm(a[i] - l) < np.linalg.norm(a[i] - r),
                np.linalg.norm(b[i] - l) > np.linalg.norm(b[i] - r),
            ]
        )
    assert heldout(a, b) == np.mean(scores)
    assert heldout(a, a) == 0.5
    assert heldout(a[:1], b[:1]) is None


def test_unsupported_states():
    def status(rows):
        return contrast(
            np.array(rows),
            None,
            None,
            np.array([0, 1]),
            np.array([1, 2]),
            np.array([0]),
        )["status"]

    assert status([[0, 3]]) == "endpoint"
    assert status([[0, 3], [1, 4]]) == "context"
    assert status([[0, 2], [1, 2]]) == "excluded"
    a = np.array([0])
    assert contrast(None, None, None, a, a, np.array([0])) == {"status": "neutral"}


def test_no_vacuous_success_or_one_sided_promotion():
    v = {
        "status": "transfer",
        "matched": 1,
        "rotated": -1,
        "unmatched": 0,
        "accuracy": 1,
    }
    z = {"status": "neutral"}
    items = [[z], [z, v], [v, {**v, "matched": 0}], [v, {"status": "endpoint"}]]
    a, b = (summary(items, m) for m in (False, True))
    assert a["supported"] == 1 and a["matched"] == 0
    assert b["supported"] == 2 and b["matched"] == 1
    assert gate(summary([[v]] * 8, False)) == 1
    assert gate(summary([[{**v, "accuracy": None}]] * 8, False)) == 0
