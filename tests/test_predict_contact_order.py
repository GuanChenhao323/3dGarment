import torch
from predict_contact_order import pack_tree, predict, unpack_tree
from predict_stitch_program import read, record_json
from train_port_stream import Plan


def test_deep(tmp_path):
    v = {}
    for _ in range(320):
        v = {4: v}
    p = tmp_path / "tree.json"
    record_json(p, pack_tree(v))
    assert unpack_tree(read(p)) == v


def test_fresh_beam():
    torch.manual_seed(53)
    torch.set_num_threads(1)
    net = Plan(4).eval()
    r = predict(net, torch.randn(2, 4))
    assert len(r) == 2 and all(z["tree"] for z in r)
