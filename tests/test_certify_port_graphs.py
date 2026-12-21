from experiments.structure import certify_port_graphs as c


def test_ties_and_unfinished_lists():
    p = {"slots": {"x": ["line"], "y": ["arc"]}, "stitches": [[["x", 0], ["y", 0], 1]]}
    q = {**p, "stitches": [[["x", 0], ["y", 0], 0]]}
    a = {"nodes": 3, "plans": [{"plan": p, "score": 1}] * 4, "stop": 0}
    b = {"plans": [{"plan": q, "score": 1}] * 4, "stop": 0}
    z = c.compare(a, b)
    assert z["graphs"] and z["exact8"] and not z["plans"]
    b["plans"][1]["score"] = 1.00000001
    z = c.compare(a, b)
    assert z["tol"] and not z["exact8"]
    assert not c.compare({**a, "stop": 1}, b)["tol"]
    assert not c.compare(a, {**b, "plans": []})["tol"]
