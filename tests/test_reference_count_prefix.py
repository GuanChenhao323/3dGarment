from experiments.structure.reference_count_prefix import intervene


def test_reference_reuses_and_retains_missing():
    row = {"entries": [{"code": [4, 2, 1], "plan": {"failure": "node_limit"}}]}
    plans, origin = intervene(row, [4, 2, 1, 1, 1], [4, 3, 3, 2, 0], None)
    assert origin == {"ref3": "reused", "ref5": "range"}
    assert plans["ref3"]["failure"] == "node_limit"
    assert plans["ref5"]["failure"] == "range"


def test_unseen_combination_only_supplies_totals():
    c = [4, 3, 2, 1, 1]

    def gen(requests):
        assert requests == {"ref3": [(4, 3, 2)], "ref5": [tuple(c)]}
        return {
            "address": {"ref3": [1], "ref5": [0]},
            "entries": [{"code": c[:n], "plan": n} for n in (5, 3)],
        }

    plans, origin = intervene({"entries": []}, c, c, gen)
    assert plans == {"ref3": 3, "ref5": 5}
    assert set(origin.values()) == {"decoded"}
