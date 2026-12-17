"""Check published subgroup arithmetic without reading private sample records."""

import csv
from pathlib import Path


def data(stem):
    with (Path(__file__).resolve().parents[1] / "reports" / (stem + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {k: int(v) if v.removeprefix("-").isdigit() else v for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def test_structural_exclusions():
    x = {r["support"]: r for r in data("contour_ambiguity")}
    assert {k: r["n"] for k, r in x.items()} == {
        "exact": 177,
        "miss": 49,
        "other": 128,
        "panel": 45,
        "edge": 1,
        "complete": 3,
    }
    for k in x["exact"]:
        if k == "support" or k.startswith("median_"):
            continue
        assert x["exact"][k] == x["miss"][k] + x["other"][k]
        assert x["miss"][k] == sum(x[s][k] for s in ("panel", "edge", "complete"))
    for r in x.values():
        assert (
            r["target_le_1"]
            <= r["target_le_2"]
            == r["target_close"]
            <= r["target_le_5"]
            <= r["target_le_10"]
            <= r["changed"]
            <= r["n"]
        )
        assert r["ambiguous_escape"] <= min(r["escape"], r["ambiguous"])
        assert r["ambiguous"] <= min(r["target_close"], r["small_signed"])
        assert r["small_signed"] <= r["small_incidence"] <= r["n"]
        assert abs(r["small_signed"] - r["small_fine"]) <= r["resolution_change"]
    assert x["panel"]["changed"] == 45


def test_all_arms_and_registered_conditions():
    x = {(r["support"], r["arm"]): r for r in data("dimension_matches")}
    assert len(x) == 30
    for (group, arm), r in x.items():
        z = x[group, "original"]
        assert r["n"] == z["n"]
        assert z["complete"] + r["gain"] == r["complete"] + r["loss"]
        assert r["loss"] <= z["complete"] <= z["n"] - r["gain"]
        if group == "exact":
            for k in ("complete", "matched", "gain", "loss", "n"):
                assert r[k] == sum(x[t, arm][k] for t in ("miss", "other"))
                assert x["miss", arm][k] == sum(
                    x[t, arm][k] for t in ("panel", "edge", "complete")
                )
    assert x["miss", "original"]["complete"] == 3
    (d,) = data("dimension_decision")
    for arm in ("perimeter", "box"):
        v = x["exact", arm]
        assert d[arm] == int(
            x["panel", arm]["gain"] >= 10
            and v["complete"] >= 5 + x["exact", "original"]["complete"]
            and v["complete"]
            > max(x["exact", m]["complete"] for m in ("rotated", "common"))
        )
    assert d["next"] == (
        "perimeter" if d["perimeter"] else "box" if d["box"] else "length"
    )
    assert d["ambiguity"] == int(
        next(
            z["ambiguous"] for z in data("contour_ambiguity") if z["support"] == "panel"
        )
        >= 23
    )


def test_signed_maps_and_shared_program():
    raw = data("signed_lengths")
    x = {(r["support"], r["arm"]): r for r in raw}
    assert len(raw) == len(x) == 16
    for (s, a), r in x.items():
        for f in (
            "endpoint",
            "initial",
            "finish",
            "family",
            "direction",
            "program",
            "common",
            "seam_equal",
            "ease",
            "gather",
        ):
            assert r[f + "_all"] <= r[f] <= r["n"]
            if s == "exact":
                assert r[f] == x["miss", a][f] + x["other", a][f]
        assert (
            r["common_clean_self"]
            <= r["common"]
            <= r["program"]
            <= r["direction"]
            <= r["family"]
        )
        assert (
            r["common"]
            <= r["finish"]
            <= r["endpoint"]
            <= min(r["seam_equal"], r["ease"], r["gather"])
        )
        if a != "mode":
            assert all(
                r[k] == x[s, "early"][k] for k in ("family", "direction", "program")
            )
        if a == "free":
            assert r["initial"] == r["finish"] and r["official_joint"] == "na"
        else:
            assert r["official_joint"] <= r["official_verified"] <= r["n"]
    assert x["miss", "free"]["endpoint"] <= 11
    diff = data("signed_pairs")
    assert len(diff) == 60
    for r in diff:
        s, k, f = r["support"], r["against"], r["metric"]
        b = x[s, k][f]
        assert b + r["gain"] == x[s, "early"][f] + r["loss"]
        assert r["loss"] <= b <= x[s, k]["n"] - r["gain"]
    z = x["miss", "early"]
    (d,) = data("signed_decision")
    assert [d[k] for k in ("family", "direction", "amount", "geometry", "common")] == [
        49 - z["family"],
        z["family"] - z["direction"],
        z["direction"] - z["program"],
        z["program"] - z["common"],
        z["common"],
    ]
    if z["program"] <= 24:
        assert d["next"] == max(("family", "direction", "amount"), key=d.get)
    else:
        assert d["next"] == ("geometry" if d["geometry"] >= 10 else "rematch")


def test_vector_support_and_joint_training_values():
    a = {r["support"]: r for r in data("signed_options")}
    b = {r["support"]: r for r in data("signed_amounts")}
    c = {r["support"]: r for r in data("signed_lengths") if r["arm"] == "early"}
    assert a.keys() == b.keys() == c.keys() | {"type_fail"}
    for k, r in a.items():
        z = b[k]
        assert z["n"] == r["n"]
        if k != "type_fail":
            assert [r["typed_kind"], r["typed_side"], r["typed_three"]] == [
                c[k]["family"],
                c[k]["direction"],
                c[k]["program"],
            ]
        for j in ("kind", "side", "three"):
            assert (
                r["typed_" + j] + r["mode_gain_" + j]
                == r["mode_" + j] + r["mode_loss_" + j]
            )
            assert (
                max(r["typed_" + j], r["mode_" + j])
                <= r["bundle_" + j]
                <= r["seam_" + j]
                <= r["n"]
            )
        assert r["overlap"] == 0
        assert (
            sum(r[j] for j in ("equal_ease", "equal_gather", "ease_gather", "mixed"))
            == r["n"] - r["typed_kind"]
        )
        for arm, old in (("typed_", "typed_"), ("any_", "bundle_")):
            lo, q, d, hi = [
                z[arm + j] for j in ("median", "quantile", "donor", "independent")
            ]
            assert (
                r[old + "three"]
                == lo
                <= min(q, d)
                <= max(q, d)
                <= hi
                <= r[old + "side"]
            )
            assert d - z[arm + "donor_extra"] == q - z[arm + "quantile_extra"]
        for j in ("median", "quantile", "donor", "independent"):
            assert z["typed_" + j] <= z["any_" + j]
    x = b["type_fail"]
    assert a["type_fail"]["bundle_kind"] == 20
    assert x["n"] == 21 and x["any_median"] == 0
    assert data("signed_options_decision") == [
        {"type": 20, "numerical": 0, "next": "joint"}
    ]
    action = (
        "joint"
        if x["any_donor"] >= 10
        else "factorized"
        if x["any_independent"] >= 10
        else "continuous"
    )
    assert data("signed_amount_decision") == [
        {"donor": x["any_donor"], "independent": x["any_independent"], "next": action}
    ]


def test_blind_neighbor_recovery():
    rows = data("bundle_neighbor_geometric") + data("bundle_neighbor_signed")
    z = {(r["support"], r["arm"]): r for r in rows}
    assert len(rows) == len(z) == 16
    for (s, a), r in z.items():
        old = z[s, "typed"]
        assert r["program"] + r["loss"] == old["program"] + r["gain"]
        assert r["gain"] + r["loss"] <= r["changed"] <= r["n"]
        assert r["program"] <= r["direction"] <= r["family"] <= r["n"]
        if a == "fixed":
            assert (old["family"], old["direction"]) == (r["family"], r["direction"])
        if s == "all":
            assert (
                r["hits"] <= r["side_hits"] <= r["family_hits"] <= r["matched"] == 10138
            )
            assert r["family"] <= r["complete"] == 181
    assert z["all", "typed"]["program"] == 94 and z["all", "typed"]["hits"] == 8594
    assert (
        z["exact", "typed"]["program"] == 70 and z["type_fail", "typed"]["program"] == 0
    )
    t = z["type_fail", "joint"]["program"]
    win = z["all", "joint"]["program"] > max(
        z["all", a]["program"] for a in ("typed", "fixed", "shift")
    )
    assert data("bundle_neighbor_decision") == [
        {
            "execute": int(win),
            "recovered": t,
            "next": "project" if win else "construct" if t >= 3 else "stop",
        }
    ]


def test_candidate_nesting_and_observed_fallback():
    inventory = {r["support"]: r for r in data("signed_amounts")}
    actual = {(r["support"], r["arm"]): r for r in data("bundle_neighbor_signed")}
    rows = data("bundle_pool")
    assert len(rows) == len(inventory) == 5
    for r in rows:
        k = r["support"]
        old = inventory[k]
        assert r["n"] == old["n"]
        assert old["any_donor"] == r["full"] >= r["observed"] >= r["near"] >= r["joint"]
        assert r["full"] >= r["observed"] >= r["shifted"] >= r["shift"]
        assert r["fixed_full"] == r["fixed_observed"] == old["typed_donor"]
        assert r["fixed"] <= r["fixed_near"] <= min(r["fixed_observed"], r["near"])
        assert r["near"] + r["shifted_only"] == r["shifted"] + r["aligned_only"]
        for arm in ("typed", "fixed", "joint", "shift"):
            if (k, arm) in actual:
                assert actual[k, arm]["program"] == r[arm]
    x = next(r for r in rows if r["support"] == "type_fail")
    (d,) = data("bundle_pool_decision")
    assert x["full"] - x["observed"] == d["median_loss"] == 0
    assert x["observed"] - x["near"] == d["shortlist_loss"] == 11
    assert x["near"] - x["joint"] == d["ranking_loss"] == 4
    assert d["next"] == "input"


def test_execution_and_fixed_drawing_programs():
    scores = data("bundle_execution_scores")
    assert len(scores) == 12
    x = {(r["support"], r["method"]): r for r in scores}
    assert x["all", "typed"] == data("typed_transfer_scores")[0]
    old = {r["arm"]: r for r in data("bundle_neighbor_geometric")}
    for s, n in (("all", 500), ("novel", 42), ("unseen", 111)):
        for k in old:
            z = x[s, k]
            assert (
                z["n"]
                == n
                == sum(
                    z[j]
                    for j in (
                        "valid",
                        "generation_rejected",
                        "relation_rejected",
                        "solver_failed",
                    )
                )
            )
            assert z["joint"] <= min(z["verified"], z["self_pass"], z["full_rule"])
            assert z["verified"] <= z["strict"] <= z["t2"] <= n
            assert z["peak_um"] <= 10000
            if s == "all" and z["valid"] == 500:
                assert (
                    z["hits"] == old[k]["hits"] and z["full_rule"] == old[k]["program"]
                )
    y = data("bundle_execution_transfers")
    assert len(y) == 8
    for k in ("typed", "joint"):
        rows = [r for r in y if r["method"] == k]
        assert {r["transition"]: r["n"] for r in rows} == {
            "gain": 6,
            "loss": 5,
            "both": 89,
            "neither": 400,
        }
        for field in (
            "valid",
            "verified",
            "directed",
            "t1_fail",
            "stable_cut",
            "t2",
            "self_pass",
            "joint",
        ):
            assert sum(r[field] for r in rows) == x["all", k][field]


def test_paired_execution_decision():
    z = {
        r["method"]: r for r in data("bundle_execution_scores") if r["support"] == "all"
    }
    (d,) = data("bundle_execution_decision")
    pairs = data("bundle_execution_pairs")
    assert len(pairs) == 36 and all(r["groups"] == 325 for r in pairs)
    a = z["joint"]
    controls = {r["control"]: r for r in pairs if r["metric"] == "joint"}
    assert set(controls) == {"typed", "fixed", "shift"}
    for r in pairs:
        k = r["metric"]
        b = z[r["control"]]
        if k.endswith("_ppm"):
            delta = a[k[:-3] + "sum"] - b[k[:-3] + "sum"]
            assert abs(r["delta_ppm"] - delta / 500) <= 0.500001
        else:
            assert r["delta_ppm"] == 2000 * (a[k] - b[k])
            if k not in ("over", "fixed", "harmed"):
                assert r["higher"] - r["lower"] == a[k] - b[k]
    base = z["typed"]
    assert d["paired"] == int(
        all(min(r["lo_ppm"], r["group_lo"]) > 0 for r in controls.values())
    )
    assert d["verified"] == int(a["verified"] >= base["verified"])
    assert d["cut"] == int(a["t1_fail"] <= base["t1_fail"])
    assert d["fidelity"] == int(
        all(base[k] - a[k] <= 1000000 for k in ("iou_sum", "f1_sum"))
    )
    assert d["adopt"] == min(d[k] for k in ("paired", "verified", "cut", "fidelity"))
