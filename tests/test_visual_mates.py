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


def test_model_decoding_and_reference_factor_isolation():
    from score_visual_mates import decode, measure

    x, y = pair()
    logits = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    prior = np.zeros(5)
    amount = np.full(5, np.log(1.25))
    out = logits, prior, amount
    cat, val, raw, post = decode(100, *out)
    assert cat == ("gather", False) and raw == 100 and val == 1.25 and post == 125
    measured = measure(x, y, out)
    assert measured["project_both"] == 0 and measured["factor_both"] == 1
    logits[3] = 2
    wrong = measure(x, y, out)
    assert (
        wrong["project_both"] == wrong["factor_both"] == 0 and wrong["oracle_both"] == 1
    )
    assert not wrong["gather_match"]


def test_generated_context_cannot_see_partner_vertices_and_flip_is_retained():
    from infer_visual_archive import MODELS, context, operation
    from score_stitch_program import reference
    from score_visual_archive import rule_hits, validate

    from tests.test_stitch_program import record

    p = reference(record())[0]
    xs, _ = context(p)
    p.panels["b"].vertices += 13
    p.panels["b"].sync_edges()
    assert context(p)[0] == xs
    out = (np.array([0, 0, 0, 0, 1]), np.zeros(5), np.full(5, np.log(1.5)))
    ops = [operation(x, out) for x in xs]
    assert ops[0] == ["gather", ["b", 0], ["a", 0], 1.5]
    pred = {m: ops for m in MODELS}
    pred["self"] = 0
    assert len(validate(p, pred)) == 3
    assert rule_hits(ops, [["gather", ["a", 0], ["b", 0], 1.5]]) == (0, 0)
    pred[MODELS[0]] = ops[1:]
    with pytest.raises(ValueError):
        validate(p, pred)
