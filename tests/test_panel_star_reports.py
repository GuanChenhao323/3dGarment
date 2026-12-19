from tests.test_plan_evidence_tables import read


def test_matched_alternatives():
    realized = {(r["support"], r["arm"], r["seed"]): r for r in read("realized_scores")}
    results = read("matchededit_scores")
    for r in results:
        old = realized[r["support"], r["arm"], r["seed"]]
        assert r["errors"] == old["miss"] <= r["n"] == old["n"]
        assert r["terms"] >= r["errors"] + r["multi"]
        assert r["errors"] >= r["pooled"] >= r["matched"]
        for key in ("matched", "pooled"):
            assert r[key] >= max(r[key + "_win"], r[key + "_shift"])
            assert (
                r[key + "_win"] - r[key + "_shift"]
                == r[key + "_gain"] - r[key + "_loss"]
            )
    types = read("matchededit_types")
    for tag in ("all", "novel", "unseen"):
        for arm in ("typed", "shuffled", "marginal"):
            for view in ("whole", "parts"):
                by_seed = [
                    r
                    for r in results
                    if (r["support"], r["arm"], r["view"]) == (tag, arm, view)
                ]
                by_type = [
                    r
                    for r in types
                    if (r["support"], r["arm"], r["view"]) == (tag, arm, view)
                ]
                assert len(by_seed) == len(by_type) == 3
                for k in set(by_seed[0]) - {"seed", "support", "n", "arm", "view"}:
                    assert sum(z[k] for z in by_seed) == sum(z[k] for z in by_type)


def test_preserve_whole_results_and_local_denominators():
    old = {(r["support"], r["seed"], r["reader"]): r for r in read("intdraw_scores")}
    rows = read("panelstar_scores")
    index = {(r["support"], r["seed"], r["reader"], r["subset"]): r for r in rows}
    assert len(index) == len(rows) == 90
    for (tag, seed, k, subset), r in index.items():
        original = index[tag, seed, "original", subset]
        prior = old[tag, seed, k]
        assert r["joint"] == prior["joint"] <= r["n"] == prior["n"]
        assert (
            r["target"] == original["target"] and r["eligible"] == original["eligible"]
        )
        assert (
            r["target"]
            >= r["initial"]
            >= r["stable"]
            >= r["requests"]
            >= r["reference"]
            >= r["self_ok"]
            >= r["passed"]
        )
        assert r["stable"] >= r["geometry"] >= r["passed"]
        assert original["passed"] - r["passed"] == r["gain"] - r["loss"]
        if k != "m_mode":
            assert r["initial"] == original["initial"]
        if subset == "directed":
            if k == "equal":
                assert not r["requests"]
            for f in (
                "target",
                "initial",
                "stable",
                "requests",
                "reference",
                "self_ok",
                "passed",
                "geometry",
                "gain",
                "loss",
            ):
                assert r[f] <= index[tag, seed, k, "panels"][f]
    effects = read("panelstar_effects")
    assert len(effects) == 48
    for r in effects:
        assert r["lo_ppm"] <= r["hi_ppm"] and r["group_lo"] <= r["group_hi"]
        assert (
            r["target"]
            == index[r["support"], 1212, r["control"], r["subset"]]["target"]
        )


def test_relaxed_and_fixed_panel_results():
    def index(name):
        rows = read(name + "_scores")
        lookup = {(r["support"], r["subset"], r["seed"], r["reader"]): r for r in rows}
        assert len(lookup) == len(rows) == 90
        return lookup

    local = index("panelstar")
    relaxed = index("panelbound")
    stages = index("panelrole")
    for key, r in stages.items():
        original = local[key]
        limit = relaxed[key]
        for f in ("target", "n", "initial", "stable", "requests", "passed"):
            assert original[f] == limit[f]
        assert limit["count"] >= r["structure"] == limit["structure"]
        assert r["commands"] == limit["commands"]
        assert r["fixed_structure"] == original["stable"]
        assert r["fixed_commands"] == original["requests"]
        for f in ("structure", "kind", "donor", "commands"):
            assert r[f] >= r["fixed_" + f]
        for prefix in ("", "fixed_"):
            assert (
                r["target"]
                >= r[prefix + "structure"]
                >= r[prefix + "kind"]
                >= r[prefix + "donor"]
                >= r[prefix + "commands"]
            )
        if key[1] == "directed" and key[-1] == "equal":
            assert r["kind"] == 0


def test_structural_supplement_links():
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "paper"
    for name in ("structural_diagnostics.md", "manuscript.md"):
        for link in re.findall(r"\]\(([^)]+)\)", (root / name).read_text("utf8")):
            if not link.startswith("https://"):
                assert (root / link.split("#")[0]).is_file()


def test_supported_type_vectors_and_panel_errors():
    roles = {
        (r["support"], r["seed"]): r
        for r in read("panelrole_scores")
        if r["subset"] == "directed" and r["reader"] == "original"
    }
    scored = read("panelkind_scores")
    pairs = read("panelkind_pairs")
    assert len(scored) == 9 and len(pairs) == 54
    for r in scored:
        t = roles[r["support"], r["seed"]]
        assert r["stable"] == t["fixed_structure"]
        assert r["wrong"] == r["stable"] - t["fixed_kind"]
        assert r["wrong"] >= r["no_vector"] >= r["no_slot"]
        assert r["no_vector"] == sum(
            r[k] for k in ("changed_error", "missing_only", "same_only")
        )
        sub = [
            z for z in pairs if (z["support"], z["seed"]) == (r["support"], r["seed"])
        ]
        assert len(sub) == 6
        assert (
            sum(z["exclusive"] for z in sub)
            <= r["wrong"]
            <= sum(z["wrong"] for z in sub)
        )
        for k in ("mode", "joint"):
            assert r[k + "_loss"] <= t["fixed_kind"]
            assert r[k + "_gain"] <= r["wrong"] - r["no_vector"]
            assert all(z[k] <= z["recoverable"] <= z["wrong"] for z in sub)
            assert sum(z[k] for z in sub) >= r[k + "_gain"]
    assert (
        sum(r["wrong"] - r["no_vector"] for r in scored if r["support"] == "unseen")
        == 205
    )
