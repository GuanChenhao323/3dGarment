import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fit_visual_mates import Model, batch, label, pack
from mate_image_features import D, describe
from probe_mate_length import Answer, Prefix


def pair():
    return Prefix("A", "B", 0, 1, 3, 3, 1, "line", 100), Answer(
        150, "gather", False, 1.5
    )


def test_geometry_never_uses_declaration():
    x, y = pair()
    z = Answer(150, "ease", True, 0.03)
    assert label(x, y, "geometry") == label(x, z, "geometry")
    assert label(x, z, "program")[0] == 1
    assert label(x, y, "program")[0] == 4
    assert label(x, y, "geometry")[1] == label(x, z, "program")[1]
    vocab = {}
    f1 = pack([("a", [(x, y)])], vocab, False)
    f2 = pack([("a", [(x, z._replace(length=0))])], vocab, False)
    assert not vocab and all(
        torch.equal(a, b) for a, b in zip(f1[0], f2[0], strict=True)
    )
    assert all(not len(v) for v in f1[2].values())


def test_batch_and_readout():
    x, y = pair()
    v = {}
    f, starts, labels = pack([("1", [(x, y)]), ("2", [(x, y), (x, y)])], v, True)
    im = torch.randn(2, D)
    a, b, c, idx, order = batch(f, starts, im, np.array([1, 0]))
    assert order.tolist() == [1, 2, 0] and idx.tolist() == [0, 0, 1]
    model = Model(len(v))
    model.eval()
    for out, ref in zip(model(a, b, c, idx), model(im, *f), strict=True):
        assert torch.allclose(out, ref[order], atol=1e-5)
    loss = model.objective(model(a, b, c, idx), labels["program"][order])
    loss.backward()
    assert torch.isfinite(loss) and model.image[0].weight.grad.abs().sum() > 0


def test_features_ignore_hidden_rgb():
    def extract(col):
        f = io.BytesIO()
        Image.new("RGBA", (12, 12), col).save(f, format="PNG")
        return describe(f.getvalue())

    assert np.array_equal(extract((0, 0, 0, 0)), extract((255, 255, 255, 255)))
    assert not np.array_equal(extract((0, 0, 0, 255)), extract((255, 255, 255, 255)))
