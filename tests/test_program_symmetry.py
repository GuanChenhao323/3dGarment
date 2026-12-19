from program_relabeling import solve
from resolve_program_symmetry import align


def test_optimized_assignment_is_exact():
    links = []
    pred = {}
    truth = {}
    for j in range(5):
        for i in range(2):
            a, b = ("center", 2 * j + i), ("leaf" + str(j), i)
            links.append((a, b))
            truth[a, b] = ("gather", a, 1.1 + 0.1 * (4 - j), 160)
            pred[a, b] = ["gather", a, b, 1.1 + 0.1 * j]
    wrong = dict(pred)
    wrong[links[0]] = ["seam_equal", *links[0]]
    methods = {"good": pred, "bad": wrong}
    slow = solve(links, methods, truth)
    fast = align(links, methods, truth)
    assert fast["core_maps"] == 1 and slow["maps"] == 120
    for k in methods:
        assert slow["methods"][k]["edits"] == fast["methods"][k]["edits"]
    assert fast["methods"]["good"]["edits"] == [0, 0, 0]
    assert fast["methods"]["bad"]["edits"] == [1, 1, 1]
