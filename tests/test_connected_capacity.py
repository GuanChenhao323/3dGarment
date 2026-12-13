from audit_connected_capacity import Inventory
from connected_seam_cuts import cuts
from index_connected_panels import key
from stitch_topology import contour_key


def example(a, b, flip):
    return {"x": a, "y": b}, [(("x", 0), ("y", 1), flip)]


def test_blind_component_library():
    ts = [contour_key(*example(x, y, 1))[0] for x, y in [(3, 4), (5, 6)]]
    db = {
        "components": ts,
        "train": [[0], [1]],
        "cuts": [[(key(a), key(b), u, v, p) for a, b, p, u, v in cuts(t)] for t in ts],
    }
    pool = Inventory(db)
    assert pool.assess(example(3, 4, 1), "exact")["seen"]
    z = pool.assess(example(3, 6, 1), "exact")
    assert not z["seen"] and z["width"] == 1
    assert pool.assess(example(3, 6, 0), "exact")["width"] == 5
    r = pool.assess(example(3, 9, 1), "exact")
    assert r["one_side"] and r["width"] == 5
