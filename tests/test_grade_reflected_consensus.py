from experiments.structure.grade_reflected_consensus import menu, search


def test_independent_choices_compose_only_within_a_design():
    opt = {
        "original": [0, ["gather", 0, 1.3]],
        "first": [0, 0],
        "second": [["gather", 0, 1.3]] * 2,
    }
    opt.update(confidence=opt["second"], midpoint=opt["original"])
    assert len(menu(opt)) == 3

    def score(choices):
        return {
            "sewn": 4 if choices[0] == (0, 0) and choices[1] == menu(opt)[2] else 1,
            "exact": 0,
        }

    start = {"sewn": 1, "exact": 0}
    assert search([opt, opt], score, start) == ({"sewn": 4, "exact": 0}, 9, 0)
    assert search([opt] * 8, None, start) == ({"sewn": 4, "exact": 0}, 6561, 1)
    zero = dict.fromkeys(start, 0)
    assert search([opt] * 8, None, zero) == (zero, 6561, 0)
