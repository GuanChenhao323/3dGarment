import project_geometry_amounts as proj
import pytest
from grade_symmetric_execution import geometry
from symmetric_tables import GROUPS, MAIN, METRICS, gate, stratum, tables

from tests.test_plan_evidence_tables import read


def test_blind_reuse(monkeypatch):
    ops = [["seam_equal", ["a", 0], ["b", 1]]]
    item = {
        "variants": {
            "procedure": {"owner": "equal"},
            "equal": {"operations": ops, "status": "ok"},
        }
    }
    monkeypatch.setattr(proj, "parse_output", lambda *a: (object(),))
    monkeypatch.setattr(proj, "choose", lambda *a: ({"contour": ops}, []))
    monkeypatch.setattr(proj, "tighten", lambda *a: (None, "inside"))
    ans = proj.project(item, "{}", None, False)
    assert not ans["solutions"]
    assert ans["owners"] == dict.fromkeys(proj.NAMES, "direct")
    with pytest.raises(ValueError, match="independent geometry"):
        proj.project(item, '{"relations":[]}', None, False)
    monkeypatch.setattr(
        proj,
        "choose",
        lambda *a: ({"contour": [["ease", ["a", 0], ["b", 1], 0.1]]}, []),
    )
    with pytest.raises(ValueError, match="role"):
        proj.project(item, "{}", None, False)


def test_invalid():
    from program_peer_tables import FIELDS

    zero = dict.fromkeys(FIELDS, 0)
    zero["generation_rejected"] = 1
    item = {"invalid": "missing"}
    old = {"results": {"geometry_procedure": zero, "geometry_equal": zero}}
    ans = proj.project(item, "", None, False)
    scores, proofs = geometry(10, "", item, old, ans, None)
    assert not proofs and len(scores) == 5 and all(x == zero for x in scores.values())
    with pytest.raises(ValueError, match="rejection"):
        geometry(10, "", item, old, {**ans, "rejected": False}, None)


def test_gate():
    a = {
        "n": 500,
        "joint": 10,
        "verified": 11,
        "t2": 14,
        "t1_fail": 8,
        "iou_ppm": 500000,
        "f1_ppm": 700000,
    }
    b = {**a, "joint": 9, "verified": 10, "iou_ppm": 1000000, "f1_ppm": 1200000}
    assert gate(a, b)
    for key, z in (
        ("joint", 9),
        ("verified", 10),
        ("t2", 13),
        ("t1_fail", 9),
        ("iou_ppm", 499999),
        ("f1_ppm", 699999),
    ):
        assert not gate({**a, key: z}, b)
    with pytest.raises(ValueError, match="denominators"):
        gate({**a, "n": 499}, b)


def test_matching_groups():
    for k, (g, p) in zip(GROUPS, [(1, 1), (1, 0), (0, 1), (0, 0)], strict=True):
        assert (
            stratum({"P_" + MAIN: {"complete": p}, "G_" + MAIN: {"complete": g}}) == k
        )
    with pytest.raises(ValueError, match="population"):
        tables([])


def test_totals():
    rows = read("symmetric_scores")
    full = {r["method"]: r for r in rows if r["group"] == "all"}
    old = {r["method"]: r for r in read("paired8_lookup_scores")}
    prev = {(r["policy"], r["mode"]): r for r in read("reserve_scores")}
    assert len(rows) == 40 and len(full) == 14
    for k, r in full.items():
        arm, mode = k.split("_", 1)
        assert r["n"] == 500 and r["joint"] <= min(
            r["full_rule"], r["verified"], r["own"]
        )
        if mode in ("equal", "direct"):
            name = (
                ("geometry" if arm == "G" else "program")
                + "_"
                + (
                    "equal"
                    if mode == "equal"
                    else "emitted"
                    if arm == "E"
                    else "procedure"
                )
            )
            for f, v in r.items():
                if f not in ("group", "method"):
                    assert old[name][f] == (
                        round(v / r["n"]) if f.endswith("_ppm") else v
                    )
        if arm != "G" and mode != "equal":
            key = ("procedure" if arm == "P" else "emitted") + (
                "_contour" if mode.startswith("contour") else ""
            )
            base = prev[key, "tight" if mode.endswith("_tight") else "original"]
            assert all(
                base[f] == v for f, v in r.items() if f not in ("method", "group")
            )
        if mode == MAIN:
            strata = [z for z in rows if z["method"] == k and z["group"] in GROUPS]
            assert len(strata) == 4
            assert all(
                sum(s[f] for s in strata) == v
                for f, v in r.items()
                if f not in ("group", "method")
            )
    assert len([r for r in rows if r["group"] == "unseen" and r["n"] == 111]) == 14


def test_paired_effects():
    full = {r["method"]: r for r in read("symmetric_scores") if r["group"] == "all"}
    rows = read("symmetric_effects")
    assert (
        len(rows)
        == len({(x["mode"], x["method"], x["control"], x["metric"]) for x in rows})
        == 12 * len(METRICS)
    )
    for r in rows:
        k = r["metric"]
        a = full[r["method"] + "_" + r["mode"]]
        b = full[r["control"] + "_" + r["mode"]]
        n = a["n"]
        assert r["higher"] + r["lower"] <= n
        net = a[k] - b[k]
        if not k.endswith("_ppm"):
            assert net == r["higher"] - r["lower"]
            net *= 10**6
        assert abs(r["ppm"] - net / n) <= 0.500001
        assert r["lo"] <= r["ppm"] <= r["hi"]
