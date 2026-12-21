from experiments.structure import cross_contact_amounts as amounts
from experiments.structure import evaluate_contact_instructions as reader
from experiments.structure import evaluate_contact_programs as programs
from experiments.structure.plot_contact_programs import ROOT, figure
from tests.test_plan_evidence_tables import read


def test_reported_programs():
    assert figure() == (ROOT / "paper/contact_programs.svg").read_text(encoding="utf8")
    s = {(r["support"], r["method"]): r for r in read("contact_program_scores")}
    (c,) = read("contact_program_ceiling")
    assert len(s) == 9 and c["n"] == 42 and c["full"] == 0
    assert [programs.decision(s, c)] == read("contact_program_gate")
    for r in read("spatial_contact_image_scores"):
        if r["input"] == "combined" and (r["support"], r["method"]) in s:
            a = s[r["support"], r["method"]]
            assert a["graph"] == r["graph"] == a["incidence"]
            assert (
                a["valid"]
                + sum(
                    a[k]
                    for k in (
                        "empty",
                        "infeasible",
                        "live_limit",
                        "over_budget",
                        "node_limit",
                    )
                )
                == a["n"]
            )
    for r in [*s.values(), c]:
        assert (
            r["common"]
            <= r["full"]
            <= r["direction"]
            <= r["kind"]
            <= r["oriented"]
            <= r["incidence"]
            <= r["valid"]
        )
        assert r["common"] <= r["exact"] <= r["oriented"]
    changes = read("contact_program_changes")
    pairs = read("contact_program_pairs")
    assert len(pairs) == 81 and len(changes) == 48
    for r in pairs:
        t, k = r["support"], r["metric"]
        a, b = [s[t, r[m]] for m in ("method", "baseline")]
        assert a[k] - b[k] == r["gain"] - r["loss"]
        assert round((a[k] - b[k]) * 1e6 / a["n"]) == r["delta_ppm"]
        v = [x for x in changes if x["support"] == t and x["metric"] == k]
        if v and r["method"] == "local" and r["baseline"] == "unconditional":
            assert sum(x["n"] for x in v) == a["n"]
            for f in ("gain", "loss"):
                assert sum(x[f] for x in v) == r[f]


def test_transfer_preserves_roles():
    a, b, c = [1, 0, 1], [1, 0, 2], [1, 1, 2]
    codes = {k: [b, c, b, None] for k in amounts.DONORS}
    codes["shift"] = [b, c, c, None]
    codes["original"] = [a, a, None, c]
    r = amounts.transfer(codes)
    assert r["joint"] == [b, a, None, c]
    assert r["reverse"] == [a, c, b, None]
    codes["shift"][0] = None
    assert amounts.transfer(codes)["shared_joint"] == codes["original"]


def test_readers():
    ceiling = read("contact_request_ceiling")
    assert len(ceiling) == 5 and all(
        r["choices"] == 11 and r["full"] == 0 for r in ceiling
    )
    sets = []
    for name, module, count in (("request", reader, 60), ("cross", amounts, 132)):
        prefix = "contact_" + name
        s = {(r["support"], r["arm"], r["method"]): r for r in read(prefix + "_scores")}
        sets.append(s)
        assert len(s) == count
        assert [module.decision(s)] == read(prefix + "_gate")
        p = read(prefix + "_pairs")
        assert len(p) == 192
        for x in p:
            t, m, k = x["support"], x["arm"], x["metric"]
            a = s[t, m, x.get("method", "joint")]
            b = s[t, m, x["baseline"]]
            assert a[k] - b[k] == x["gain"] - x["loss"]
            assert round(1e6 * (a[k] - b[k]) / a["n"]) == x["delta_ppm"]
    original, cross = sets
    for (t, m, key), r in cross.items():
        src = original[t, m, "joint" if key in ("reverse", "vector") else "original"]
        assert r["role_changes"] == 0 and r["direction"] == src["direction"]
        assert r["common"] <= r["full"] <= r["direction"] <= r["valid"] <= r["n"]
        assert r["ordered_changes"] <= r["changed"] <= r["values"]
        assert r["fixed"] + r["harmed"] <= r["matched"]
        if key in ("vector", "original"):
            assert r["full"] == src["full"] and r["common"] == src["common"]
        if key == "reverse":
            j = cross[t, m, "joint"]
            assert (r["fixed"], r["harmed"], r["values"]) == (
                j["harmed"],
                j["fixed"],
                j["values"],
            )


def test_geometry():
    s = {(r["support"], r["layout"], r["method"]): r for r in read("contact_drawings")}
    assert len(s) == 36
    for r in read("paired_drawings"):
        if r["layout"] == "partners" and (r["support"], "coupled", r["method"]) in s:
            assert {**r, "layout": "coupled"} == s[r["support"], "coupled", r["method"]]
    for (_, _, m), r in s.items():
        assert (
            sum(
                r[k]
                for k in (
                    "valid",
                    "generation_rejected",
                    "solver_failed",
                    "relation_rejected",
                )
            )
            == r["n"]
        )
        assert (
            r["exact_joint"]
            <= r["joint"]
            <= r["verified"]
            <= r["strict"]
            <= r["complete"]
            <= r["valid"]
        )
        assert r["strict"] <= r["t2"] <= r["valid"]
        assert r["joint"] <= min(r["self_pass"], r["full_rule"])
        assert 0 <= r["peak_um"] <= (0 if m == "raw" else 10000)
    p = read("contact_drawing_pairs")
    effects = read("contact_drawing_effects")
    assert len(p) == 150 and len(effects) == 48
    for r in p:
        t, k = r["support"], r["metric"]
        a = s[t, r["layout"], r["method"]]
        b = s[t, r["other_layout"], r["baseline"]]
        assert r["rise"] + r["fall"] <= a["n"] == b["n"]
        if k.endswith("_ppm"):
            assert abs(a[k] - b[k] - r["delta_ppm"]) <= 1
        else:
            assert a[k] - b[k] == r["rise"] - r["fall"]
            assert round((a[k] - b[k]) * 1e6 / a["n"]) == r["delta_ppm"]
        if (
            t == "all"
            and r["other_layout"] == "unconditional"
            and k in ("complete", "t2", "verified", "joint")
        ):
            for metric in ("oriented", "exact", "full"):
                v = [
                    x for x in effects if x["metric"] == k and x["structure"] == metric
                ]
                assert sum(x["n"] for x in v) == 500
                assert sum(x["gain"] for x in v) == r["rise"]
                assert sum(x["loss"] for x in v) == r["fall"]


def test_rejection_effects_keep_the_full_denominator():
    effects = read("contact_generation_effects")
    scores = {
        (r["support"], r["layout"], r["method"]): r for r in read("contact_drawings")
    }
    assert len(effects) == 120
    for (t, m, p), r in scores.items():
        if m == "coupled" or p not in ("raw", "program"):
            continue
        for k in ("iou_ppm", "f1_ppm", "t2", "verified", "joint"):
            v = {
                x["part"]: x
                for x in effects
                if (x["support"], x["layout"], x["method"], x["metric"]) == (t, m, p, k)
            }
            assert set(v) == {"rejected", "generated"}
            assert (
                v["rejected"]["rise"] == 0
                and v["rejected"]["count"] == r["generation_rejected"]
            )
            assert sum(x["count"] for x in v.values()) == r["n"]
            assert all(
                x["n"] == r["n"] and x["rise"] + x["fall"] <= x["count"]
                for x in v.values()
            )
            difference = r[k] - scores[t, "coupled", p][k]
            scale = 1 if k.endswith("_ppm") else 1e6 / r["n"]
            assert (
                abs(difference * scale - sum(x["delta_ppm"] for x in v.values())) <= 2
            )


def test_possible_layout_recoveries():
    paths = read("contact_failure_paths")
    assert len(paths) == 16
    s = {(r["layout"], r["subset"], r["method"]): r for r in paths}
    outputs = {
        r["layout"]: r
        for r in read("contact_drawings")
        if r["support"] == "all" and r["method"] == "program"
    }
    orders = {
        r["method"]: r for r in read("contact_program_scores") if r["support"] == "all"
    }
    for (arm, tag, m), r in s.items():
        assert (
            r["n"]
            >= r["complete"]
            >= r["aligned"]
            >= r["t2_aligned"]
            >= r["verified_aligned"]
            >= r["joint"]
            >= r["exact_joint"]
        )
        assert r["joint"] - s[arm, tag, "fixed"]["joint"] == r["recovered"] >= 0
        if tag == "all":
            for k in tuple(r)[3:]:
                assert sum(s[arm, u, m][k] for u in ("miss", "other", "exact")) == r[k]
            if m == "fixed":
                for k in ("n", "complete", "joint", "exact_joint"):
                    assert r[k] == outputs[arm][k]
            assert s[arm, "exact", m]["n"] == orders[arm]["common"]
            assert r["n"] - s[arm, "miss", m]["n"] == orders[arm]["full"]
    assert s["coupled", "all", "pool"]["recovered"] == 2
