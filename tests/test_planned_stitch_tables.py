"""Reconcile public paired effects and cross-run structure counts."""

from tests.test_completed_tables import rows
from tests.test_contact_guidance_tables import index


def split(table):
    for (tag, *rest), r in table.items():
        if tag != "all":
            continue
        for k, v in r.items():
            if isinstance(v, int):
                assert v == sum(table[(t, *rest)][k] for t in ("seen", "unseen"))


def contrasts(table, name):
    for p in rows(name + "_pairs"):
        key = (p["support"],)
        if "stage" in p:
            key += (p["stage"],)
        a = table[key + (p["method"],)]
        b = table[key + (p["control"],)]
        n = p["n"]
        assert a["n"] == n == b["n"] == p["higher"] + p["lower"] + p["tied"]
        metric = p["metric"]
        diff = a[metric] - b[metric]
        if metric.endswith("_ppm"):
            assert abs(p["ppm"] - diff) <= 1
        else:
            if metric not in ("over", "harmed") and not metric.endswith("_three"):
                assert diff == p["higher"] - p["lower"]
            assert p["ppm"] == round(diff * 1e6 / n)


def test_structure():
    name = "planned_stitch_structure"
    counts = index(name, "support", "stage", "method")
    assert len(counts) == 36
    split(counts)
    for (tag, stage, method), r in counts.items():
        assert r["n"] == {"all": 388, "seen": 312, "unseen": 76, "other": 238}[tag]
        assert (
            r["exact"]
            <= r["collapsed"]
            <= r["oriented"]
            <= r["sewn_order"]
            <= r["incidence"]
            <= r["graph"]
            <= r["degrees"]
            <= r["slots"]
            <= r["valid"]
            <= r["n"]
        )
        assert r["incidence"] <= r["both"] <= min(r["panels"], r["stitches"])
        for k in (
            "panels",
            "stitches",
            "slots",
            "valid",
            "degrees",
            "short",
            "extra",
            "both",
        ):
            assert r[k] == counts[tag, stage, "historical"][k]
        if stage == "selected":
            for k in ("graph", "degrees", "exact", "oriented", "collapsed", "valid"):
                assert r[k] <= counts[tag, "any", method][k]
    contrasts(counts, name)


def test_subdivision():
    prior = index("beam_contour_capacity", "support", "method")
    counts = index("planned_stitch_structure", "support", "stage", "method")
    sub = index("planned_stitch_subdivision", "support", "stage", "method")
    assert len(sub) == 27
    split(sub)
    for key, r in sub.items():
        tag, stage, _ = key
        for k in ("n", "graph", "collapsed", "exact"):
            assert r[k] == counts[key][k]
        assert r["old"] == prior[tag, "all_beams"]["beam_graph"]
        assert r["graph"] == r["added"] + r["overlap"]
        assert r["old"] == r["lost"] + r["overlap"]
        assert r["union"] == r["graph"] + r["lost"] <= r["n"]
        assert r["exact"] <= r["sizes"] <= r["total"] <= r["collapsed"]
        summed = r["total"] + r["fewer"] + r["more"]
        if stage == "any":
            assert summed <= r["collapsed"]
        else:
            assert summed == r["collapsed"]
