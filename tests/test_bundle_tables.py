"""Check complete denominators and paired endpoints without any private designs."""

from tests.test_completed_tables import rows
from tests.test_contact_guidance_tables import index


def test_paired_counts():
    for stem in ("legacy", "structure"):
        a = index("bundles_" + stem + "_scores", "support", "method")
        assert len(a) == 15
        for (s, m), r in a.items():
            assert r["n"] == {"all": 388, "unseen": 76, "new_graph": 34}[s]
            assert (
                r["exact"]
                <= r["collapsed"]
                <= r["oriented"]
                <= r["sewn_order"]
                <= r["incidence"]
                <= r["both"]
                <= min(r["panels"], r["stitches"])
                <= r["valid"]
                <= r["n"]
            )
            assert (
                r["supported"]
                <= min(r["bundles_supported"], r["masks_supported"])
                <= r["n"]
            )
        pairs = index("bundles_" + stem + "_pairs", "support", "control", "metric")
        assert len(pairs) == 3 * 4 * 9
        for (s, b, k), r in pairs.items():
            assert r["method"] == "joint"
            assert r["n"] == r["higher"] + r["lower"] + r["tied"] == a[s, b]["n"]
            assert r["higher"] - r["lower"] == a[s, "joint"][k] - a[s, b][k]
            assert r["ppm"] == round(1e6 * (r["higher"] - r["lower"]) / r["n"])
            assert r["lo_ppm"] <= r["hi_ppm"]


def test_decode_and_novelty():
    a = index("bundles_structure_scores", "support", "method")
    for r in rows("bundles_decode_counts"):
        assert r["n"] == 388
        assert r["valid"] == a["all", r["method"]]["valid"]
        assert (r["mismatch"] == 0) == (r["method"] == "joint")
    for r in rows("bundles_audit_scores"):
        v = a[r["support"], r["method"]]
        assert r["n"] == v["n"] and r["checked_novel"] == 34
        assert r["named_exact"] <= r["named_graph"] <= r["incidence"] == v["incidence"]
        assert r["named_exact"] <= r["exact"] == v["exact"]
        assert (
            r["named_exact"] <= r["occupancy"] <= r["lengths"] <= r["roster"] <= r["n"]
        )
    assert a["new_graph", "joint"]["exact"] == 2


def test_identity_and_topology_partitions():
    a = index("bundles_structure_scores", "support", "method")
    named = index("bundles_audit_scores", "support", "method")
    parts = index("bundles_partition", "support", "arm", "reason")
    assert len(parts) == 30
    for (s, m), v in named.items():
        t = a[s, m]
        group = [r for (tag, arm, _), r in parts.items() if (tag, arm) == (s, m)]
        assert sum(r["n"] for r in group) == t["n"]
        bins = ("incidence", "sewn_order", "oriented", "collapsed", "exact", "matched")
        for r in group:
            assert r["n"] == v[r["reason"]] == sum(r[b] for b in bins)
        remaining = t["n"]
        for k in bins[:-1]:
            remaining -= sum(r[k] for r in group)
            assert remaining == t[k]
        assert remaining == sum(r["matched"] for r in group)
        assert v["exact_wrong_roster"] == parts[s, m, "wrong_roster"]["matched"]
