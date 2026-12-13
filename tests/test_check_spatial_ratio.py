from check_spatial_ratio import MODES, audit_requests


def test_supplied_roles_dont_leak():
    a, b = ["a", 0], ["b", 1]
    g = {"stitches": [[a, b, False]]}
    truth = [["gather", a, b, 1.5]]
    rules = {m: [0] for m in ("late", *MODES)}
    rules.update(
        {
            m: [["gather", 0, 1.5]]
            for m in ("roles", "declared", *("given_" + m for m in MODES))
        }
    )
    a, b = audit_requests(g, rules, truth, [[30.0, 5.0]])
    assert not a["given"] and not a["role"] and "local" not in a
    assert b["given"] and b["role"] and "late" not in b and b["given_local"]["hit"] == 1
