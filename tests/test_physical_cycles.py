from read_bundle_roles import emit

from experiments.structure.predict_physical_cycles import normalize, ordered


def test_serialization_reversal_keeps_the_same_real_donor():
    codes = [0, 1, 2, 3, 4, 5, 6]
    bank = [[], [(codes, [0.0] * 7, 1)]]
    for reverse in range(2):
        for flip in range(2):
            v = [(i, i, 2 * reverse + flip) for i in range(7)]
            opts, raw = normalize([("a", "b")], [[(), v]], bank)
            assert opts[0][1] == tuple((i, i, flip) for i in range(7))
            for code, sorted_code in zip(codes, raw[1][0][0], strict=True):
                op = emit((code if code < 5 else code - 2, 0.0), 0)
                for j in range(2):
                    local = ordered.core.role(sorted_code, j)
                    if not op:
                        assert local == 0
                    else:
                        assert (local in (1, 3)) == (op[1] == (j ^ reverse))
                        assert (local > 2) == (op[0] == "gather")
