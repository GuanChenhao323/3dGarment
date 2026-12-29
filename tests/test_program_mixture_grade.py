from experiments.structure import grade_program_mixture as grade


def test_switching_is_only_a_bound_on_entire_programs():
    a, b = ("u", 0), ("u", 1)
    x, y = ("v", 0), ("v", 1)
    data = ({"u": 2, "v": 2}, [(a, x, 0), (b, y, 1)])
    rules = {(a, x): ("gather", a, 1.6, 100.0), (b, y): ("ease", b, 0.05, 100.0)}
    target = grade.signed.rings(grade.signed.annotated(data, truth=rules), True)
    first = [["gather", 0, 1.6], 0]
    second = [0, ["ease", 0, 0.05]]
    programs = {
        k: first
        for k in (
            "original",
            "lookup",
            "independent",
            "marginal",
            "shared",
            *grade.COMPONENTS,
        )
    }
    programs["branch3"] = second
    r = grade.audit(data, programs, target)
    assert r["whole"]["full"]["cost"] == r["shared"]["full"]["cost"] == 1
    assert r["switch"]["full"]["cost"] == 0
    programs["branch2"] = [first[0], second[1]]
    r = grade.audit(data, programs, target)
    assert r["whole"]["full"]["cost"] == 0 and r["shared"]["full"]["cost"] == 1
