import pytest
from draw_external_fronts import SAMPLE, N, order
from grade_external_fronts import shift
from measure_external_fronts import fidelity, key, represent
from score_stitch_program import parse_output

from sewable.gen.stitch_program import compact
from tests.test_stitch_prefix import sample


def test_no_reference_orientation_assumption():
    a, b = ("l", 0), ("r", 1)
    c, d = ("l", 1), ("r", 0)
    x = {"l": 3, "r": 4}
    assert key((x, [(a, b, 1), (c, d, 0)])) == key((x, [(d, c, 1), (b, a, 0)]))
    assert key((x, [(a, b, 1), (c, d, 0)])) != key((x, [(a, d, 1), (c, b, 0)]))


def test_curves_and_motion():
    v = sample()
    v.pop("relations")
    for p in v["panels"]:
        p["verts"] = [[107, 30], [193, 40], [154, 197]]
        p["edges"] = [["line"], ["quad", [17, -3]], ["line"]]
    source = parse_output(compact(v), "geometry")[0]
    assert represent(source) == 8
    assert fidelity(source, source)["complete"]
    assert fidelity(None, source)["iou_ppm"] == 0
    v["panels"][0]["edges"][1] = ["cubic", [0, 0], [1, 1]]
    with pytest.raises(ValueError, match="Unsupported"):
        represent(parse_output(compact(v), "geometry")[0])


def test_permutation():
    n = N * SAMPLE
    x = [shift(i, n) for i in range(1, n + 1)]
    assert sorted(x) == list(range(1, n + 1))
    assert all(i != j and (i - j) % N == 0 for i, j in enumerate(x, 1))
    assert order(["c", "a", "b"]) == order(["b", "c", "a"])


def test_extra_panels_change_the_denominator():
    from compare_external_fronts import balanced

    assert balanced(600000, 10, 5) == 300000
    assert balanced(400000, 2, 4) == 400000
    assert balanced(0, 0, 3) == 0
    assert balanced(999999, 3, 3) == 999999


def test_foreground_leaves_smooth_field_featureless():
    import io

    import numpy as np
    from draw_external_fronts import foreground_descriptor
    from PIL import Image

    im = np.full((192, 192, 3), 183, dtype=np.uint8)
    with io.BytesIO() as buf:
        Image.fromarray(im).save(buf, format="PNG")
        assert not foreground_descriptor(buf.getvalue()).any()
    im[50:150, 70:110] = 40
    with io.BytesIO() as buf:
        Image.fromarray(im).save(buf, format="PNG")
        z = foreground_descriptor(buf.getvalue()).reshape(12, 12, 10)
    assert z[5, 5, 0] > 0.8 and not z[0].any()
