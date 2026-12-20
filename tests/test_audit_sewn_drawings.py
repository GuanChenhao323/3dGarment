from experiments.structure.audit_sewn_drawings import level


def test_levels_preserve_ties_and_priority():
    checks = [(j, "k", False, j == 2) for j in range(3)]
    bank = [{}, {}, {"k": True}]
    assert level(checks, bank) == "default"
    checks[2] = (2, "k", False, False)
    assert level(checks, bank) == "word"
    bank[1]["k"] = True
    assert level(checks, bank) == "named"
    bank[0]["k"] = True
    assert level(checks, bank) == "sized"
