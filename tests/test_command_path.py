from itertools import product

from decompose_joint_commands import FIELDS, STEPS, path


def test_replacements_keep_same_plans():
    for k in FIELDS:
        for control, modal, pred, joint in product((0, 1), repeat=4):
            run = {
                "marginal_base": {"mode_" + k: control, k: 1 - control},
                "typed_base": {"mode_" + k: modal, k: pred},
                "typed_joint": {k: joint},
            }
            values = path(run, k)
            assert values == [control, modal, pred, joint]
            d = [values[b] - values[a] for a, b in STEPS.values()]
            assert sum(d[:3]) == d[-1] and d[0] + d[1] == d[-2]
