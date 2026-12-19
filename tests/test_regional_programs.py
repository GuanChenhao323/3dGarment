import torch
from train_regional_programs import DIM, D, Fusion, parameters, regional


def test_shared_quadrant_mapping_and_independent_cells():
    layer = Fusion()
    a = torch.randn(3, 4, DIM)
    b = torch.zeros(3, D)
    out = layer(torch.cat([a.flatten(1), b], dim=1))
    expected = (layer.region(a).flatten(1) + layer.cells(b)) / 2**0.5
    torch.testing.assert_close(out, expected)
    same = layer(torch.cat([a[:, 0:1].expand(-1, 4, -1).flatten(1), b], dim=1))
    q = (same - layer.cells(b) / 2**0.5).view(3, 4, 96)
    torch.testing.assert_close(q[:, 0], q[:, 3])


def test_matched_initial_states():
    torch.manual_seed(1212)
    a = regional([3, 4])
    torch.manual_seed(1212)
    b = regional([3, 4])
    assert parameters(a) == parameters(b)
    assert a.net(torch.randn(3, 4 * DIM + D)).shape == (3, 7)


def test_interventions_move_only_the_requested_stream():
    from decode_regional_programs import interventions

    a = torch.arange(8 * (4 * DIM + D)).reshape(8, -1)
    z = interventions(a)
    assert torch.equal(z["both_rotated"], a.roll(4, 0))
    assert torch.equal(z["intact"], a)
    for k in ("cells_rotated", "regions_rotated"):
        b = z[k]
        cells = k == "cells_rotated"
        assert torch.equal(b[:, :-D], a[:, :-D].roll(0 if cells else 4, 0))
        assert torch.equal(b[:, -D:], a[:, -D:].roll(4 if cells else 0, 0))


def test_regional_tables_recover_original_and_pairwise_counts():
    from tests.test_plan_evidence_tables import read

    scores = {(r["support"], r["method"]): r for r in read("regional_scores")}
    fixed = {(r["support"], r["method"]): r for r in read("regional_readers")}
    orig = {
        r["support"]: r
        for r in read("typed_repeat_scores")
        if r["seed"] == 1212 and r["method"] == "typed"
    }
    bank = {
        r["support"]: r["any"]
        for r in read("repeated_coverage")
        if r["pool"] == "union" and r["metric"] == "incidence"
    }
    assert len(scores) == 12 and len(fixed) == 18
    for (tag, k), v in scores.items():
        assert v["n"] == v["failed"] + v["valid"] == orig[tag]["n"]
        assert (
            v["exact"]
            <= v["oriented"]
            <= v["incidence"]
            <= v["both"]
            <= min(v["panels"], v["stitches"])
        )
        assert (
            v["graph_missing"] + v["graph_wrong"] + v["graph_success"] == v["incidence"]
        )
        assert v["graph_success"] <= v["named"] <= v["complete"]
        assert v["hits"] <= v["match"] <= min(v["target"], v["pred"])
        assert v["novel_hit"] <= v["outside"] == v["n"] - bank[tag]
        assert v["incidence"] - orig[tag]["incidence"] == v["up"] - v["down"]
        if k == "original":
            for h in ("both", "incidence", "oriented", "exact"):
                assert v[h] == orig[tag][h]
            assert (
                v["named"] == orig[tag]["operations_full_rule"] and v["novel_hit"] == 0
            )
            assert v["hits"] == orig[tag]["operations_three"]
        if k == "marginal":
            assert v["mode_hits"] == v["hits"] and v["mode_named"] == v["named"]
    for (tag, k), v in fixed.items():
        for h in ("target", "pred", "match", "complete"):
            assert v[h] == scores[tag, "original"][h]
        assert v["full_rule"] - scores[tag, "original"]["named"] == v["up"] - v["down"]
        assert v["three"] <= v["match"] and v["other_hits"] <= v["other_match"]
        if k == "mode":
            assert v["three"] == scores[tag, "original"]["mode_hits"]
            assert v["full_rule"] == scores[tag, "original"]["mode_named"]
    previous = {
        r["support"]: r
        for r in read("realized_scores")
        if r["arm"] == "typed" and r["seed"] == 1212
    }
    probes = read("regional_confusions")
    assert len(probes) == 12
    for v in probes:
        old = previous[v["support"]]
        assert v["miss"] == old["miss"] and v["matched"] == old["matched"]
        if v["method"] == "original":
            for h in ("truth", "single", "same", "both", "swap", "rotated"):
                assert v[h] == old[h]
    effects = read("regional_effects")
    assert len(effects) == 11
    for r in effects:
        table = fixed if r["test"] == "fixed" else scores
        delta = (
            table["all", r["arm"]][r["metric"]]
            - table["all", r["control"]][r["metric"]]
        )
        assert r["groups"] == 325 and delta == r["up"] - r["down"]
        assert r["delta_ppm"] == 2000 * delta
