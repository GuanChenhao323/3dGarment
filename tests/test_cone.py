import torch
from draw_cone import targets
from permission_history import stage


def test_boundary_projection_and_role_swap():
    v = torch.tensor([[95.0, 105.0], [103.0, 100.0], [122.0, 100.0], [100.0, 122.0]])
    c = [["ease", 0, 0.05]] * 3 + [["ease", 1, 0.05]]
    out = targets(v, c)
    assert out[0].tolist() == [100.0, 100.0]
    assert torch.equal(out[1], v[1])
    torch.testing.assert_close(out[2], out[3].flip(0))
    torch.testing.assert_close(out[2, 0], 1.05 * out[2, 1])
    torch.testing.assert_close(
        (out[2] - v[2]) @ torch.tensor([1.05, 1.0]),
        torch.tensor(0.0),
        atol=3e-5,
        rtol=0.0,
    )
    assert torch.equal(targets(v, c, True), targets(v, [0] * 4))


def test_phase_keeps_preexisting_and_weightless_hits():
    hits = dict.fromkeys([-1, 0, 10, 20, 30, 40, 239], 0)
    assert stage(hits) == "none"
    hits[40] = 3
    assert stage(hits) == "gravity"
    hits[30] = 2
    assert stage(hits) == "closure"
    hits[-1] = 1
    assert stage(hits) == "placement"
