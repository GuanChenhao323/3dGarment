from audit_ordered_instructions import annotated, match, rings

from experiments.structure.cross_draft_choice import compare


def test_complementary_failures_on_one_map():
    shape = ({"a": 3, "b": 2}, [(("a", 0), ("b", 1), 0), (("a", 2), ("b", 0), 1)])
    target = annotated(
        shape,
        truth={
            (("a", 0), ("b", 1)): ("gather", ("a", 0), 1.2, 100),
            (("a", 2), ("b", 0)): ("ease", ("b", 0), 0.04, 150),
        },
    )
    cmds = {"ordinal": [["gather", 0, 1.2], 0], "port_whole": [0, ["ease", 1, 0.04]]}

    def result():
        levels = {
            k: match(rings(annotated(shape, ops=v), True), rings(target, True))
            for k, v in cmds.items()
        }
        return compare(shape, cmds, levels, target, "port")

    r = result()
    assert r["full"]["either"] == 1 and r["full"]["switch"] == 0
    assert len(r["full"]["replace"]) == 1
    cmds["port_whole"][1][2] = 0.09
    r = result()
    assert r["direction"]["switch"] == 0 and r["full"]["switch"] == 1
