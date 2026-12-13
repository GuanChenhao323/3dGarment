from transfer_gather_edits import test_update as score
from transfer_gather_edits import transfer


def test_shared_factor():
    v = [{"ratio": r, "donor": 150, "receiver": 100} for r in [1.5, 2.0]]
    w = [{"ratio": r} for r in [1.65, 2.2]]

    def run(rule):
        return score(v, w, "ratio", 0, {0, 1}, rule, 1e-6)

    assert run("scale")["exact"] == 1
    assert run("add")["within"] == 0
    assert run("copy")["fail_edges"] == 1
    assert transfer(2, 1.5, 1.75, "add") == 2.25
