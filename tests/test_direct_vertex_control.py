import torch
from direct_vertex_control import measured_inputs, project


def test_only_measured_lengths():
    lead = tuple(torch.tensor([i]) for i in range(5))
    labels = torch.tensor([[[3.0, 0.5], [4.0, 0.8]], [[0.0, 0.0], [2.0, 0.1]]])
    src = (*lead, labels)
    (dst,) = measured_inputs([src])
    assert all(dst[i] is src[i] for i in range(5))
    assert torch.equal(dst[-1][:, 1], labels[:, 0])
    assert not torch.equal(dst[-1][:, 1], labels[:, 1])
    assert dst[-1].stride(1) == 0


def test_rejected_before_projection():
    ev = project({"status": "generation_rejected"}, {})
    assert len(ev) == 3 and all(
        r["status"] == "generation_rejected" for r in ev.values()
    )
