from collections import Counter

import numpy as np
import pytest
from factor_crossings import Factor, assemble, split


def test_new_address_preserves_marginals():
    vocab = [(), ((1, 7, 0),), ((2, 9, 0),), ((1, 8, 2),)]
    f = Factor(vocab)
    p = np.array([0.2, 0.3, 0.1, 0.4])
    q = np.exp(f.apply(np.log(p)))
    assert len(q) == 6 and q.sum() == pytest.approx(1)
    assert q[0] == pytest.approx(0.2)
    assert q[3] == pytest.approx(0.4)
    assert q[f.extended.index(((2, 7, 0),))] == pytest.approx(0.075)
    for side in [0, 1]:

        def totals(v, w, side=side):
            s = Counter()
            for k, x in zip(v[1:], w[1:], strict=True):
                s[split(k)[0], split(k)[1 + side]] += x
            return dict(s)

        assert totals(vocab, p) == pytest.approx(totals(f.extended, q))


def test_permutation_and_codes_are_joint_condition():
    a = ((0, 7, 1), (1, 4, 1), (3, 2, 0))
    b = ((0, 4, 1), (1, 7, 1), (3, 2, 0))
    assert split(a)[0] != split(b)[0]
    assert assemble(*split(a)) == a
    assert Factor([(), a, b]).extended == [(), a, b]
    with pytest.raises(ValueError):
        split(((1, 2, 0), (1, 3, 1)))


def test_failures_and_no_cross_candidate_credit():
    from grade_crossing_factors import METRICS, best

    a = best([])
    assert a["first"]["valid"] == 0 and a["four"]["short"] == 1
    b = best(
        [
            {**dict.fromkeys(METRICS, 0), "added": 1},
            {**dict.fromkeys(METRICS, 1), "added": 0},
        ]
    )
    assert b["first"]["incidence"] == 0
    assert b["four"]["incidence"] == 1 and b["four"]["new_graph"] == 0
    assert b["four"]["fail"] == 1


def test_revealing_presence_allows_other_ports_and_absence_is_pinned():
    from audit_crossing_support import allowed, inventory, reference, solve
    from propose_bundle_graphs import Search

    a, b, c = "left_a", "wb_b", "wb_c"
    keys = [(a,), (b,), (c,), (a, b), (b, c)]
    panel = [(), (1, 0, 0), (0, 1, 0)]
    edge = [(), ((0, 0, 2),), ((1, 1, 2),)]
    d = Search(keys, [panel, panel, panel, edge, edge])
    t, v, actions = reference(
        {
            "meta": {},
            "panels": [{"name": k, "edges": [0] * 3, "verts": [0] * 3} for k in (b, a)],
            "stitches": [[[b, 0], [a, 0], 0, 1]],
        }
    )
    z = np.array(
        [0.0, 1.0, 4.0] * 2 + [4.0, 0.0, 0.0] + [0.0, 1.0, 6.0] + [5.0, 1.0, 1.0]
    )
    assert allowed(d, v, "presence").tolist() == [1, 2, 4, 5, 6, 9, 10, 11, 12, 13, 14]
    assert allowed(d, v, "inside").tolist() == list(range(13))
    assert solve(d, d.costs(z), v, "presence", t)["plan"]["picks"] == [2, 2, 0, 2, 0]
    assert solve(d, d.costs(z), v, "mask", t)["plan"]["picks"] == [1, 1, 0, 1, 0]
    assert solve(d, d.costs(z), v, "cross", t)["plan"]["actions"] == actions
    stats = inventory(d, z, v, actions, [3, 3, 3, 1, 3])["stats"]
    assert (
        stats["available"]
        and stats["new"] == stats["new_four"] == 1
        and stats["top"] == 0
    )
    v[a, b] = ((2, 2, 0),)
    assert solve(d, d.costs(z), v, "cross", t)["state"] == "missing"
    assert inventory(d, z, v, actions, [3] * 5)["stats"]["cross"] == 1


def test_degree_keeps_relocated_contacts_and_counts_both_ends_of_dart():
    from probe_panel_occupancy import intervention, label
    from propose_bundle_graphs import Search

    a = "left_a"
    v = {(a,): (1, 1, 0), (a, a): ((0, 1, 0),)}
    d = Search(
        [(a,), (a, a)],
        [
            [(), (1, 1, 0), (1, 0, 1), (1, 1, 0, 0), (0, 0, 0)],
            [(), ((0, 1, 0),), ((0, 2, 0),)],
        ],
    )
    z = np.array([10.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
    assert label(v[a,], "degree") == 2
    model, ranks = intervention(d, v, z, "degree")
    assert ranks == [1]
    assert model.A.toarray()[-1].tolist() == [0, 0, 0, 0, 1, 0, 0, 0]
    model, ranks = intervention(d, v, z, "counts")
    assert ranks == [2]
    assert model.A.toarray()[-1].tolist() == [0, 0, 0, 1, 1, 0, 0, 0]
    assert intervention(d, v, z, "mask")[1] == [2]
    assert intervention(d, {(a,): (1, 1, 1)}, z, "degree") == (None, [0])
