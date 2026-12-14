"""Cross-check interval bounds, frozen roles, numeric edits and contamination counts."""

from tests.test_contact_guidance_tables import index


def test_counts():
    sizes = index("gather_parameter_minimum", "support", "stage")
    simple = index("gather_parameter_groups", "support", "stage", "method")
    assert len(sizes) == 10 and len(simple) == 70
    for (t, s), r in sizes.items():
        assert r["zero"] + r["active"] == r["n"]
        assert r["one"] + r["two"] + r["three"] + r["four_plus"] == r["active"]
        assert (
            r["one"] + 2 * r["two"] + 3 * r["three"] + 4 * r["four_plus"]
            <= r["necessary"]
            <= r["seams"]
        )
        assert r["grid_impossible"] + r["grid_more"] <= r["active"]
        assert (
            simple[t, s, "independent"]["on_grid"] == r["active"] - r["grid_impossible"]
        )
        assert simple[t, s, "garment"]["possible"] == r["one"]
        if t == "all":
            assert r["n"] == 388
            assert sizes["multi", s]["n"] == r["active"] - r["one"]
            for k, v in r.items():
                if isinstance(v, int):
                    assert v == sizes["seen", s][k] + sizes["unseen", s][k]
    for (t, s, m), r in simple.items():
        assert r["on_grid"] <= r["possible"] <= r["active"] <= r["groups"] <= r["seams"]
        assert r["permuted"] <= r["active"] * r["permutations"]
        if r["possible"] == r["active"]:
            assert r["groups"] >= sizes[t, s]["necessary"]


def test_semantics():
    simple = index("gather_parameter_groups", "support", "stage", "method")
    learned = index("gather_bindings", "support", "stage", "method")
    trace = index("gather_binding_trace", "support", "method")
    assert len(learned) == 80 and len(trace) == 24
    for (t, s, m), r in learned.items():
        base = learned[t, s, "independent"]
        assert r["groups"] <= r["variables"] <= base["variables"]
        assert r["possible"] <= r["active"] <= r["groups"] <= r["seams"]
        if (t, s, m) in simple and (s == "reference" or m != "bipartite"):
            for k in ("n", "active", "seams", "groups", "possible"):
                assert r[k] == simple[t, s, m][k]
        if t == "all":
            for k, v in r.items():
                if isinstance(v, int):
                    assert v == learned["seen", s, m][k] + learned["unseen", s, m][k]
        if s == "reference":
            assert r["groups"] == r["variables"] and r["correct"] == ""
            continue
        assert r["won"] + r["lost"] <= r["edits"]
        assert r["correct"] == base["correct"] + r["won"] - r["lost"]
        assert r["satisfied"] <= r["possible"]
        for k in ("satisfied", "full_rule", "full_gathers"):
            assert r[k] == base[k] + r[k + "_gain"] - r[k + "_drop"]
        if (t, m) not in trace:
            continue
        z = trace[t, m]
        assert z["correct"] == r["correct"]
        assert z["lost"] == r["lost"] == z["clean_loss"] + z["mixed_loss"]
        assert z["lost"] == z["irreconcilable"] + z["rescued"] + z["still_wrong"]
        assert z["remedian"] == z["correct"] + z["recovered"] - z["damaged"]
        assert z["rescued"] <= z["recovered"] <= z["mixed_seams"]
        assert (
            max(z["unchanged_variables"], r["variables"])
            <= z["protected_variables"]
            <= base["variables"]
        )
        assert (
            z["unchanged_variables"] == trace[t, "independent"]["unchanged_variables"]
        )
        assert z["conflicted"] >= r["active"] - r["possible"]
