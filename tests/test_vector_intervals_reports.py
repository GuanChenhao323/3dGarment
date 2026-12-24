from experiments.structure import interval_matching as alg
from tests.test_boundary_beam_reports import read


def test_pairing_does_not_prove_direction_or_order():
    cycles = {"a": [0, 1, 2], "b": [0, 1, 2]}
    seams = [(("a", i), ("b", i), 0) for i in range(3)]
    p = alg.geom.port_system(cycles, seams)
    ref = alg.geom.port_system(cycles, [(*seams[0][:2], 1), *seams[1:]])
    panels = {"a": "a", "b": "b"}
    identity = {k: k for k in p[2]}
    reverse = {(k, j): (k, 2 - j) for k, j in identity}
    assert alg.score(p, p, panels, identity)["signed"] == 1
    for b, mapping in ((ref, identity), (p, reverse)):
        out = alg.score(p, b, panels, mapping)
        assert out["complete"] == 1 and out["signed"] == 0


def test_interval_transitions():
    rows = read("vector_intervals")
    data = {(v["subset"], v["mode"]): v for v in rows}
    assert len(rows) == len(data) == 15
    original = data["all", "original"]
    assert [
        int(original[x])
        for x in (
            "n",
            "complete",
            "verified",
            "joint",
            "signed_verified",
            "signed_joint",
        )
    ] == [500, 184, 115, 91, 111, 87]
    for v in rows:
        assert (
            int(v["signed_joint"])
            <= int(v["signed_verified"])
            <= int(v["post_signed"])
            <= int(v["signed"])
            <= int(v["complete"])
        )
        assert (
            int(v["signed_joint"])
            <= int(v["joint"])
            <= int(v["verified"])
            <= int(v["complete"])
            <= int(v["n"])
        )
    changes = read("vector_interval_pairs")
    assert len(changes) == 70
    for v in changes:
        a = data[v["subset"], v["mode"]]
        b = data[v["subset"], v["control"]]
        f = v["metric"]
        assert int(v["gain"]) - int(v["loss"]) == int(a[f]) - int(b[f])
        if v["mode"] == "dense":
            assert int(v["maps_changed"]) == 0
