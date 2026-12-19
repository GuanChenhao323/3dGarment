from audit_balanced_reach import ARMS, STAGES, merge, tables


def test_forbid_conflicting_changes():
    a = ((1, 2), (3, 5))
    b = ((2, 4),)
    c = ((3, 1),)
    assert list(merge([a, b, c])) == [tuple(sorted(a + b)), b + c]


def test_union_counts_design_once_for_each_metric():
    v = {
        arm: {
            "winners": {k: {"both": []} for k in STAGES},
            "counts": {k: 1 for k in STAGES},
        }
        for arm in ARMS
    }
    v[ARMS[0]]["winners"]["double"]["incidence"] = []
    last = tables([{"arms": v}])[-1]
    assert last["both"] == last["incidence"] == 1
    assert last["proposals"] == 3
