import numpy as np

from experiments.structure import late_port_reader as m


def test_late_role_reader_and_shift():
    obj = {
        "panels": [{"name": p, "edges": [["line"]] * 4} for p in ("a", "b")],
        "stitches": [[["a", 0], ["b", 0], 1]],
        "relations": [0],
    }
    first, _ = m.model.extract(obj)
    second, _ = m.model.extract({**obj, "relations": [["gather", 0, 1.2]]})
    raw = {**{k: [0] for k in first.items()}, **{k: [1] for k in second.items()}}
    bank = {("a", "b", 1, 1): (0, {0: 0.0, 3: 1.2})}
    t = m.tables(raw, np.eye(2))
    plain = m.model.assemble(first.items(), bank, False)
    typed = m.model.assemble(second.items(), bank, True)
    result = m.predict({"plain": plain, "typed": typed}, bank, t, 1, 2)
    assert result["codes"]["local"] == result["codes"]["late"] == typed["operations"]
    assert result["codes"]["shift"] == plain["operations"]
    assert result["proof"]["repeat"]["gap"] == 0


def test_infeasible_roles_avoid_imaginary_consensus():
    a = ("line", "b", 1, 0, 1)
    b = ("line", "a", 1, 0, 3)
    raw = {("a", (a,)): [0], ("b", (b,)): [1]}
    lookup, _ = m.tables(raw, np.eye(2))
    plan = {
        "slots": {"a": ["line"], "b": ["line"]},
        "stitches": [[["a", 0], ["b", 0], 0]],
        "operations": [0],
    }
    codes, z = m.agree(plan, {}, lookup, 0)
    assert codes is None and z["status"] == 2
