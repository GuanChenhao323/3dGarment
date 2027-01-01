import numpy as np

from experiments.structure.contact_centers import KEYS, attribution, feasible


def test_one_center_per_contact():
    rows = [
        (
            ("a", i),
            ("b", i),
            ("gather", True),
            np.array([1.5, 1.8, 1.5, 1.8, 1.5 + i * 0.3, 1.8 - i * 0.3, 1.9, 1.8]),
        )
        for i in range(2)
    ]
    truth = {("a", i): ("gather", True, 1.5, 150) for i in range(2)}
    r = dict(zip(KEYS, feasible(rows, truth).astype(int).tolist(), strict=True))
    assert r["original"] == r["ease"] == r["union"] == r["scalar"] == 1
    assert r["joint"] == r["gather"] == r["menu"] == 0
    label = attribution([r])
    assert label["loss_gather"] == label["outside"] == 1
    rows[0] = (rows[0][0], ("c", 1), *rows[0][2:])
    assert feasible(rows, truth)[KEYS.index("menu")]
