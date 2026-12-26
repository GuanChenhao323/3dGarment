from experiments.structure import execute_height as m


def test_share_only_identical_programs():
    cache = m.cache(
        {"rules": {"equal": [0]}, "solutions": {"equal": "a"}},
        {"rules": {"typed": [["ease", 1, 2]]}, "solutions": {"typed": "b"}},
    )
    rules = {
        "height": [["ease", 1, 2]],
        "reverse": [["ease", 0, 2]],
        "mean": [0],
        "shift": [["ease", 0, 2]],
    }

    def solve(d, missing):
        assert missing == {"reverse": rules["reverse"]}
        return {"reverse": "c"}

    r = m.legacy.transfer({"status": "ok"}, cache, rules, project=solve)
    assert r["computed"] == 1 and r["solutions"] == {
        "height": "b",
        "reverse": "c",
        "mean": "a",
        "shift": "c",
    }
