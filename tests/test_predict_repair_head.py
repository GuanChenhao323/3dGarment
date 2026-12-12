import pytest

torch = pytest.importorskip("torch")
from anonymous_model import Anonymous
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from predict_anonymous import reconstruct, trajectory
from predict_repair_head import motion, redraw
from repair_training import VertexHead


def test_changed_links_rejected():
    original = {
        "meta": [],
        "stitches": [],
        "panels": [{"name": "p", "edges": [], "place": [], "verts": [[1, 2], [0, 0]]}],
    }
    with pytest.raises(ValueError):
        motion(original, dict(original, stitches=[1]))
    new = dict(original, panels=[dict(original["panels"][0], verts=[[3, 4], [0, 0]])])
    assert motion(original, new) == {"mean_vertex_um": 2000, "max_vertex_um": 4000}


def test_redraw():
    torch.manual_seed(1212)
    tokens = [OPEN, FREE, FREE, NEXT, CLOSE, FREE, FREE, END]
    plan = {"actions": tokens}
    x = torch.randn(1, 32)
    nets = {k: Anonymous(32).eval() for k in ("geometry", "program")}
    with torch.no_grad():
        values = {
            a: net(x, trajectory(tokens)[None], torch.tensor([len(tokens)]))
            for a, net in nets.items()
        }
        _, k, v, _ = values["program"]
        g, c = reconstruct(
            tokens,
            k[0].numpy(),
            v[0].numpy(),
            {a: z[3][0].numpy() for a, z in values.items()},
        )
    d = {"rank": 1, "status": "ok", "geometry": g}
    r = dict(rank=1, status="ok", **c)
    models = {"fit": VertexHead()}
    res = redraw(nets, models, x, plan, d, r)["fit"]
    assert res["geometry"] == g and not res["max_vertex_um"]
    with torch.no_grad():
        models["fit"].vertex[-1].bias.fill_(0.02)
    assert redraw(nets, models, x, plan, d, r)["fit"]["mean_vertex_um"] > 0
    with pytest.raises(ValueError):
        redraw(nets, models, x, plan, d, dict(r, visual_program=[]))
    failed = {"rank": 1, "status": "limit"}
    assert redraw(nets, models, x, {}, failed, failed)["fit"] == failed
