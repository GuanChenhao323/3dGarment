import numpy as np
import torch
from fit_internal_arcs import masked, normalize, partition, select, summary
from grade_internal_arcs import aggregate, ece, shifted


def test_isolation():
    p = partition([str(i) for i in range(10000)])
    assert sorted(i for group in p.values() for i in group) == list(range(10000))
    assert p["fit"][:128] == list(range(128))
    assert list(map(len, p.values())) == [8000, 1000, 1000]
    x = np.random.default_rng(1212).normal(size=(12, 20))
    z = normalize(x, list(range(6)))
    x[6:] *= 1e9
    assert torch.equal(z[:6], normalize(x, list(range(6)))[:6])


def test_shared_masks_and_offset():
    torch.manual_seed(1212)
    dummy = torch.ones(4, 1440)
    output = masked(dummy, torch.tensor([0, 1, 0, 3]))
    assert torch.equal(output[0], output[2])
    assert (output.reshape(-1, 10).std(1) == 0).all()
    assert shifted(torch.arange(6), [3, 0, 5, 2]).tolist() == [2, 1, 0, 5, 4, 3]


def test_selection_is_by_design_then_group_then_earlier():
    hist = {
        str(i): {"select": {"whole": k, "hits": h}}
        for i, k, h in [(16, 1, 8), (1, 0, 50), (8, 1, 9), (4, 1, 9)]
    }
    assert select(hist) == "4"


def test_design_reduction_and_calibration():
    ids = np.array([1, 1, 3, 7])
    y = np.array([[1.1, 100], [2.0, 100], [1.1, 100], [2.0, 100]])
    grid = np.array([1.1, 2.0])
    top = np.array([[1, 0], [1, 0], [0, 1], [1, 0]])
    _, _, n, nonmodal, valid, methods = aggregate(ids, y, grid, {"test_index": top})
    assert (
        n.tolist() == [2, 1, 1]
        and nonmodal.tolist() == [True, False, True]
        and valid.all()
    )
    m = methods["test"]
    assert m["whole"].tolist() == [0, 1, 1] and m["eight"].sum() == 3
    d = summary(torch.tensor(ids), torch.tensor(y), torch.tensor(m["hits"]))
    assert (d["whole"], d["hits"], d["pairs"]) == (1, 2, 3)
    assert np.isclose(ece(np.array([0.25, 0.75]), np.array([False, True]))[0], 0.25)


def test_alternative_disjointness_and_pairing():
    from check_arc_resolution import band, paired_metrics, pairs

    assert band(1.1, 10.0, 1.15, 10.0) is None
    assert band(1.1, 500.0, 1.21, 500.0) == "near"
    assert band(1.5, 500.0, 1.2, 500.0) == "middle"
    ids = np.arange(4)
    y = np.array([[t, 1000.0] for t in (1.2, 1.25, 1.3, 1.35)])
    combo = pairs(ids, [("a", "b", 1)] * 4, y)["near"]
    assert sorted(i for pair in combo for i in pair) == [0, 1, 2, 3]
    out = paired_metrics(y[:, 0], y, combo)
    assert np.all(out["choice"] == 1) and np.all(out["order"] == 1)
    tie = paired_metrics(np.full(4, 1.2), y, combo)
    assert np.all(tie["choice"] == 0.5) and np.all(tie["order"] == 0.5)


def test_joint_replay_does_not_grant_roles_or_change_command():
    import pytest
    from replay_shape_map import reconstruct

    ops = [["gather", ["a", 1], ["b", 2], 1.3]]
    case = {
        "operations": {"length": {"operations": ops}},
        "roles": {"full_rule": 1, "joint": 1},
        "bounds": [1, 1, 1],
        "all": {"joint": 1},
    }
    assert reconstruct(case, 1, 1, ops)["joint"] == 1
    assert not reconstruct(case, 0, 0, ops)["joint"]
    with pytest.raises(ValueError):
        reconstruct(case, 1, 1, [[*ops[0][:3], 1.2]])
    with pytest.raises(ValueError):
        reconstruct(None, 1, 0)
    with pytest.raises(ValueError):
        reconstruct({**case, "bounds": [0, 1, 1]}, 1, 1, ops)


def test_public_counts_and_replay():
    from plot_shape_map import ROOT, figure, read

    assert (ROOT / "paper/shape_map.svg").read_text(encoding="utf8") == figure()
    check = {
        r["method"]: r
        for r in read("arcinner_check")
        if r["subset"] == "nonmodal" and r["stage"] == "selected"
    }
    for r in read("arcres_widths"):
        ref = check[r["method"]]
        assert r["mm3"] == ref["whole"] and r["mean_log"] == ref["mae"]
    counts = {
        (r["subset"], r["source"], r["method"]): r for r in read("shapemap_totals")
    }
    for r in counts.values():
        assert int(r["joint"]) + int(r["room"]) == int(r["limit"])
        assert int(r["limit"]) + int(r["blocked"]) == int(r["donor"])
        assert int(r["exact"]) <= int(r["limit"])
    for r in read("shapemap_pairs"):
        k = r["metric"]
        a, b = [
            int(counts[r["subset"], r["source"], m][k]) for m in ("shape", r["control"])
        ]
        assert a - b == int(r["delta"]) == int(r["gain"]) - int(r["loss"])
