from experiments.structure import grade_projected_closure as g


def test_gate():
    b = {
        "signed_verified": 7,
        "signed_joint": 4,
        "t1_fail": 1,
        "iou_ppm": 2000000,
        "f1_ppm": 2200000,
    }
    a = {**b, "signed_verified": 8, "signed_joint": 5, "f1_ppm": 2197000}
    assert g.decision(a, b, 3)
    for k, v in (
        ("signed_verified", 7),
        ("signed_joint", 4),
        ("t1_fail", 2),
        ("f1_ppm", 2196999),
        ("iou_ppm", 1996999),
    ):
        assert not g.decision({**a, k: v}, b, 3)


def test_reasons():
    z = {
        k: 1
        for k in (
            "screen",
            "complete",
            "verified",
            "signed_verified",
            "full_rule",
            "self_pass",
        )
    }
    assert g.reason(z) == "both"
    for k, name in zip(
        z,
        ("outside", "unmatched", "unverified", "unsigned", "command", "self_fail"),
        strict=True,
    ):
        assert g.reason({**z, k: 0}) == name
    assert g.reason({**z, "verified": 0, "full_rule": 0}) == "unverified"


def test_executed_rules_replace_attachments(monkeypatch):
    monkeypatch.setattr(g.src.radius, "geometry", lambda _: None)
    monkeypatch.setattr(g.src.radius.solver, "restore", lambda _: None)
    monkeypatch.setattr(g.prior, "expected", lambda: None)

    def check(*args):
        assert args[-1] == [0]
        return {"full_rule": 0, "joint": 0, "self_pass": 1}

    monkeypatch.setattr(g.prior, "joint", check)
    z = g.executed(
        {"drawing": {"geometry": {}}, "solution": {"step": {}}, "rules": [0]},
        dict.fromkeys(g.FIELDS, 1),
        [],
        (),
        1,
    )
    assert z["signed_verified"] and not z["signed_joint"] and not z["full_rule"]
