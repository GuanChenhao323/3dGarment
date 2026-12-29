"""Reconcile every motion case against frozen image outcomes."""

import csv

from tests.test_cross_attach_reports import ROOT, read


def test_motion_partition():
    with (ROOT / "cross_motion_lists.csv").open(encoding="ascii") as f:
        effects = {
            (v["group"], v["layout"], v["list"]): {
                k: int(n) for k, n in v.items() if k not in {"group", "layout", "list"}
            }
            for v in csv.DictReader(f)
        }
    with (ROOT / "cross_transitions.csv").open(encoding="ascii") as f:
        old = list(csv.DictReader(f))
    cases = {(v["group"], v["layout"]): v for v in read("cross_motion")}
    assert len(effects) == 18 and len(cases) == 6
    for (g, a), v in cases.items():
        for label in ("partial", "command", "cut", "residual", "joint"):
            assert v[label] == sum(
                int(r["n"])
                for r in old
                if r["group"] == g and r["layout"] == a and r["executed"] == label
            )
        assert v["residual"] == sum(
            v[k] for k in ("isolated", "coupled", "witness", "unresolved")
        )
        assert v["prior"] <= v["witness"] and v["joint_witness"] <= v["witness"]
        for k in ("issued", "reference", "both"):
            z = effects[g, a, k]
            assert (
                sum(z[t] for t in ("isolated", "coupled", "open", "unknown"))
                == z["n"]
                == v["residual"]
            )
            assert (z["isolated"], z["coupled"]) == (v["isolated"], v["coupled"])
            assert z["only_union"] == z["unknown"] == 0
    for z in read("cross_motion_overlap"):
        pair = [cases[z["group"], a] for a in ("height", "marginal")]
        assert z["either"] + z["both"] == sum(v["residual"] for v in pair)
        assert z["repeat"] <= z["both"] <= z["either"] <= z["n"]
        for key, qty in (
            ("excluded_either", [v["isolated"] + v["coupled"] for v in pair]),
            ("joint_either", [v["joint_witness"] for v in pair]),
        ):
            assert max(qty) <= z[key] <= min(sum(qty), z["either"])
    assert [
        (v["isolated"] + v["coupled"], v["joint_witness"], v["unresolved"])
        for v in (cases["all", a] for a in ("height", "marginal"))
    ] == [(13, 2, 2), (12, 2, 2)]
