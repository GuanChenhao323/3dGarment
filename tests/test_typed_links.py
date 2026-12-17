import numpy as np
import pytest
import torch
from boundary_bundles import compile_actions
from train_aligned_quotas import Slots
from train_typed_links import marginal_loss, pool, refine, split_label


def test_loop_parallel_and_shuffle():
    keys = [("a",), ("b",), ("a", "a"), ("a", "b")]
    sel = [(1, 1, 1, 1), (1, 1, 0), ((0, 1, 2),), ((2, 0, 3), (3, 1, 0))]
    t = compile_actions(dict(zip(keys, sel, strict=True)))
    n = 10
    x = np.zeros((n, len(t), 2))
    x[:, 2] = [3, np.log(1.1)]
    x[5:, 2] = [4, np.log(2.0)]
    x[:, 0] = [2, np.log(1.05)]
    y = torch.tensor([[1, 3, 5, 7]] * n)
    bank, w, p, targets, s = refine(
        keys,
        [[(), z] for z in sel],
        y,
        np.arange(n + 1) * len(t),
        np.tile(t, n),
        x.reshape(-1, 2),
    )
    assert bank[5][0][0] == [2]
    assert [e[0] for e in bank[7]] == [[3, 0], [6, 0]]
    assert w == [2, 2, 2, 3] and s["changed"] > 0 and s["stitches"] == 30
    assert torch.equal(p[targets["shuffled"]], y)
    assert torch.equal(p[targets["typed"]], y)


def test_numerical_pooling():
    z = torch.tensor([[1000.0, 1000.0, -1000.0]], requires_grad=True)
    v = pool(z, torch.tensor([0, 0, 1]), 2)
    assert torch.allclose(
        v, torch.tensor([[1000.0 + np.log(2), -1000.0]], dtype=z.dtype)
    )
    v.sum().backward()
    assert torch.allclose(z.grad, torch.tensor([[0.5, 0.5, 1.0]]))


def test_marginal_is_sum_of_refined_probabilities():
    m = Slots(2, [[0, 1, 2], [3, 4]]).eval()
    x = torch.ones(1, 2)
    z = m.net(x)
    expected = -torch.log(z[:, :3].softmax(1)[:, 1:].sum()) - torch.log(
        z[:, 3:].softmax(1)[0, 0]
    )
    loss = marginal_loss(m, x, torch.tensor([[1, 2]]), torch.tensor([0, 1, 1, 2, 3]), 4)
    assert torch.allclose(loss, expected)
    loss.backward()


def test_invalid_amount():
    with pytest.raises(ValueError):
        split_label(3, 0.0)


def test_operation_attaches_to_sorted_original_pair_order():
    from decode_boundary_bundles import Decoder
    from plan_typed_links import attach

    keys = [("a",), ("b",), ("a", "a"), ("a", "b")]
    sel = [(1, 1, 1, 1), (1, 1, 0), ((0, 1, 2),), ((2, 0, 3), (3, 1, 0))]
    v = {
        "picks": [1] * 4,
        "actions": compile_actions(dict(zip(keys, sel, strict=True))),
    }
    decoder = Decoder(keys, [[(), s] for s in sel])
    bank = [[] for _ in range(8)]
    bank[5] = [([2], [np.log(1.05)], 12)]
    bank[7] = [([0, 0], [0.0, 0.0], 8), ([5, 0], [np.log(2.0), 0.0], 3)]
    out = attach(decoder, v, bank, np.arange(9))
    got = {
        tuple(a): op
        for (a, b, f), op in zip(out["stitches"], out["operations"], strict=True)
    }
    assert got["p001", 0] == ["gather", 0, 2.0]
    assert got["p000", 1][:2] == ["ease", 1]
    assert got["p000", 3] == 0
    assert out["mode"].count(0) == 2
    assert out["slots"] == ["a", "b"]


def test_named_diagnostic_checks_direction_and_absence():
    from anonymous_pattern import plan
    from grade_typed_links import diagnostic

    t = compile_actions(
        {("a",): (1, 0, 0), ("b",): (0, 1, 0), ("a", "b"): ((0, 1, 3),)}
    )
    _, pairs, _ = plan(t)
    v = {
        "actions": t,
        "slots": ["a", "b"],
        "stitches": pairs,
        "mode": [["gather", 1, 1.1]],
        "operations": [["gather", 0, 1.1]],
    }
    truth = {(("a", 0), ("b", 1)): ("gather", ("b", 1), 1.1, 100.0)}
    x = diagnostic(v, truth)
    assert x["mode"]["three"] == 0 and x["operations"]["unique_designs"] == 1
    assert x["operations"]["unique_seams"] == 1
    v["slots"] = ["a", "c"]
    assert diagnostic(v, truth)["operations"]["match"] == 0
    assert diagnostic({}, truth)["mode"]["target"] == 1


def test_small_and_overall_drawing_gates():
    from grade_typed_links import decision

    pairs = [
        {
            "control": m,
            "support": "all",
            "metric": "incidence",
            "lo_ppm": 1,
            "graph_lo": -1,
        }
        for m in ("marginal", "shuffled")
    ]
    scores = [
        {"method": m, "support": "all", "exact": 180}
        for m in ("typed", "joint", "marginal", "shuffled")
    ]
    scores.extend(
        [
            {"method": "typed", "support": "novel", "incidence": 9, "oriented": 5},
            {"method": "joint", "support": "novel", "incidence": 6, "oriented": 4},
        ]
    )
    assert (
        decision(scores, pairs)["draw"] == 1 and not decision(scores, pairs)["positive"]
    )
    scores[-2]["oriented"] = 4
    assert not decision(scores, pairs)["draw"]
    scores[0]["exact"] = 185
    assert decision(scores, pairs)["draw"] == 1


def test_identical_requests_reuse_only_identical_projection():
    from transfer_typed_links import transfer

    d = {"status": "ok"}
    eq = [0]
    g = [["gather", 1, 1.4]]
    old = {"rules": {"equal": eq}, "solutions": {"equal": {"same": 1}}}

    def solver(d, r):
        assert r == {"typed": g}
        return {"typed": {"new": 1}}

    t = transfer(d, old, {"typed": g, "shuffled": eq, "mode": g}, solver)
    assert t["computed"] == 1
    assert t["solutions"] == {
        "typed": {"new": 1},
        "shuffled": {"same": 1},
        "mode": {"new": 1},
    }


def test_transfer_needs_both_intervals_and_fidelity():
    from verify_typed_transfer import decision

    scores = [
        {
            "support": "all",
            "method": m,
            "verified": 100,
            "t1_fail": 25,
            "iou_sum": 10,
            "f1_sum": 10,
        }
        for m in ("typed", "mode")
    ]
    pairs = [
        {"support": "all", "control": m, "metric": "joint", "lo_ppm": 1, "graph_lo": 1}
        for m in ("mode", "shuffled")
    ]
    assert decision(scores, pairs)["replace"] == 1
    scores[0]["f1_sum"] -= 1
    assert not decision(scores, pairs)["replace"]
    pairs[0]["graph_lo"] = 0
    assert not decision(scores, pairs)["joint"]


def test_published_structural_contrasts():
    import csv
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "reports"

    def table(k):
        with (path / ("typed_" + k + ".csv")).open(newline="") as f:
            return list(csv.DictReader(f))

    a = {(r["support"], r["method"]): r for r in table("scores")}
    assert len(a) == 12
    for (label, _), r in a.items():
        assert int(r["n"]) == {"all": 500, "novel": 42, "unseen": 111}[label]
        assert (
            int(r["exact"])
            <= int(r["oriented"])
            <= int(r["incidence"])
            <= int(r["both"])
            <= int(r["valid"])
            <= int(r["n"])
        )
    for r in table("pairs"):
        s, k = r["support"], r["metric"]
        assert int(a[s, "typed"][k]) - int(a[s, r["control"]][k]) == int(
            r["gain"]
        ) - int(r["loss"])
    b = {(r["support"], r["method"], r["reader"]): r for r in table("address")}
    for (s, k, reader), x in b.items():
        if reader == "operations":
            y = b[s, k, "mode"]
            for f in ("target", "pred", "match", "complete", "other_match"):
                assert x[f] == y[f]
            for f, t in (("three", "unique_seams"), ("full_rule", "unique_designs")):
                assert int(x[f]) - int(y[f]) == int(x[t]) - int(y[t])


def test_overlap_in_joint_reversals_counted_once():
    from check_typed_transfer import summarize

    def row(mask):
        return {
            "verified": int(not mask & 1),
            "strict": 1,
            "complete": 1,
            "full_rule": int(not mask & 2),
            "self_pass": int(not mask & 4),
            "joint": int(mask == 0),
        }

    a = [row(0)] * 8
    b = [row(i) for i in range(8)]
    assert list(summarize(a, b).values()) == [1] * 7
    assert not sum(summarize(b, a).values())
    b[3]["joint"] = 1
    with pytest.raises(ValueError):
        summarize(a, b)


def test_seed_average_uses_one_row_per_image():
    from repeat_typed_grade import ALL, PAIRED, means

    def design(bits):
        return {
            "runs": {
                s: {
                    "scores": {
                        "typed": dict.fromkeys(PAIRED, int(b)),
                        "marginal": dict.fromkeys(PAIRED, 0),
                    }
                }
                for s, b in zip(ALL, bits, strict=True)
            }
        }

    x = means([design("101"), design("010")], "marginal")
    assert x.shape == (2, len(PAIRED))
    assert np.allclose(x[:, 1], [2 / 3, 1 / 3])


def test_first_obstruction_is_not_counted_twice():
    from repeat_typed_grade import transitions

    good = {"valid": 1, "panels": 1, "stitches": 1, "incidence": 1}
    a = {**good, "incidence": 0}
    assert transitions(a, good) == "loss_partners"
    assert transitions(good, {**a, "panels": 0, "stitches": 0}) == "gain_panels"
    assert transitions(good, {**a, "stitches": 0}) == "gain_stitches"
    assert transitions({**a, "valid": 0}, good) == "loss_invalid"
    assert transitions(a, a) is None


def test_transfer_matches_original_archived_arms():
    import csv
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "reports"

    def read_rows(file):
        with (path / file).open(newline="") as f:
            return list(csv.DictReader(f))

    current = {
        (r["support"], r["method"]): r for r in read_rows("typed_transfer_scores.csv")
    }
    assert len(current) == 12
    for r in read_rows("neutral_joint_scores.csv"):
        if r["method"] in ("categorical", "equal", "separate") and r["support"] in (
            "all",
            "unseen",
        ):
            v = current[r["support"], r["method"]]
            assert all(v[k] == value for k, value in r.items())
    reversals = {
        (r["support"], r["control"], r["direction"]): r
        for r in read_rows("typed_transfer_reversals.csv")
    }
    for r in read_rows("typed_transfer_pairs.csv"):
        if r["metric"] != "joint":
            continue
        s, k = r["support"], r["control"]
        assert int(current[s, "typed"]["joint"]) - int(current[s, k]["joint"]) == int(
            r["higher"]
        ) - int(r["lower"])
        for direction, field in (("gain", "higher"), ("loss", "lower")):
            t = reversals[s, k, direction]
            assert (
                sum(
                    int(t[j])
                    for j in (
                        "reference",
                        "instruction",
                        "both",
                        "own",
                        "reference_own",
                        "instruction_own",
                        "all_three",
                    )
                )
                == int(t["discordant"])
                == int(r[field])
            )


def test_repeated_differences_and_obstruction_counts():
    import csv
    from pathlib import Path

    from repeat_typed_grade import ALL, CONTROLS, PAIRED

    def table(name):
        with (
            Path(__file__).resolve().parents[1]
            / "reports"
            / ("typed_repeat_" + name + ".csv")
        ).open(newline="") as f:
            return list(csv.DictReader(f))

    totals = {(r["support"], r["seed"], r["method"]): r for r in table("scores")}
    pairs = table("pairs")
    assert len(totals) == 27 and len(pairs) == 3 * len(ALL) * len(CONTROLS) * len(
        PAIRED
    )
    for r in pairs:
        label, s, c, k = r["support"], r["seed"], r["control"], r["metric"]
        assert (
            int(totals[label, s, "typed"][k]) - int(totals[label, s, c][k])
            == int(r["net"])
            == int(r["gain"]) - int(r["loss"])
        )
        if k == "incidence":
            for d in ("gain", "loss"):
                assert sum(
                    int(r[d + "_" + t])
                    for t in ("invalid", "panels", "stitches", "partners")
                ) == int(r[d])
    for r in table("average"):
        selected = [
            v
            for v in pairs
            if all(r[k] == v[k] for k in ("support", "control", "metric"))
        ]
        assert {v["seed"] for v in selected} == set(ALL)
        assert int(r["delta_ppm"]) == round(
            1e6 * sum(int(v["net"]) for v in selected) / (int(r["n"]) * len(ALL))
        )
