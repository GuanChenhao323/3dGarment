import numpy as np
import torch
from fit_internal_arcs import masked, normalize, partition, select, summary
from grade_internal_arcs import aggregate, ece, shifted


def test_isolation():
    p = partition([str(i) for i in range(10000)])
    assert sorted(i for group in p.values() for i in group) == list(range(10000))
    assert p["fit"][:128] == list(range(128))
    assert list(map(len, p.values())) == [8000, 1000, 1000]
    x = np.random.default_rng(1212).normal(size=(12, 20))
    z = normalize(x, list(range(6)))
    x[6:] *= 1e9
    assert torch.equal(z[:6], normalize(x, list(range(6)))[:6])


def test_shared_masks_and_offset():
    torch.manual_seed(1212)
    dummy = torch.ones(4, 1440)
    output = masked(dummy, torch.tensor([0, 1, 0, 3]))
    assert torch.equal(output[0], output[2])
    assert (output.reshape(-1, 10).std(1) == 0).all()
    assert shifted(torch.arange(6), [3, 0, 5, 2]).tolist() == [2, 1, 0, 5, 4, 3]


def test_selection_is_by_design_then_group_then_earlier():
    hist = {
        str(i): {"select": {"whole": k, "hits": h}}
        for i, k, h in [(16, 1, 8), (1, 0, 50), (8, 1, 9), (4, 1, 9)]
    }
    assert select(hist) == "4"


def test_design_reduction_and_calibration():
    ids = np.array([1, 1, 3, 7])
    y = np.array([[1.1, 100], [2.0, 100], [1.1, 100], [2.0, 100]])
    grid = np.array([1.1, 2.0])
    top = np.array([[1, 0], [1, 0], [0, 1], [1, 0]])
    _, _, n, nonmodal, valid, methods = aggregate(ids, y, grid, {"test_index": top})
    assert (
        n.tolist() == [2, 1, 1]
        and nonmodal.tolist() == [True, False, True]
        and valid.all()
    )
    m = methods["test"]
    assert m["whole"].tolist() == [0, 1, 1] and m["eight"].sum() == 3
    d = summary(torch.tensor(ids), torch.tensor(y), torch.tensor(m["hits"]))
    assert (d["whole"], d["hits"], d["pairs"]) == (1, 2, 3)
    assert np.isclose(ece(np.array([0.25, 0.75]), np.array([False, True]))[0], 0.25)
