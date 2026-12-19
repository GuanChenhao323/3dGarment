import pytest
import torch
from prepare_anonymous import measured as reference_measure
from train_masked_seams import (
    SWAP,
    Reader,
    decisions,
    feature_bank,
    features,
    hide,
    measured,
)


def panel(name, w=60):
    return {
        "name": name,
        "verts": [[0, 0], [w, 0], [w, 50], [0, 50]],
        "edges": ["line"] * 4,
    }


def drawing():
    return {
        "panels": [panel("a"), panel("b", 80)],
        "stitches": [
            [["a", 0], ["b", 0], 1],
            [["a", 1], ["a", 2], 0],
            [["a", 3], ["b", 2], 0],
        ],
    }


def encode(bank, k="context"):
    return hide(*map(torch.from_numpy, features(bank)), k)


@pytest.mark.parametrize("idx", [0, 1, 2])
def test_mask_all_occurrences_including_self_and_mate(idx):
    bank = feature_bank(drawing())
    ref = encode(bank)
    visible = encode(bank, "visible")
    for a in bank[3][idx][:2]:
        bank[1][a] += 100
    assert torch.equal(ref[idx], encode(bank)[idx])
    assert not torch.equal(visible[idx], encode(bank, "visible")[idx])
    assert not torch.equal(ref, encode(bank))
    assert torch.equal(encode(bank, "measured"), encode(bank))
    assert not encode(bank, "structure")[:, :, -14:].any()


def test_rename_and_reverse_pair_order():
    g = drawing()
    x = encode(feature_bank(g))
    for p in g["panels"]:
        p["name"] = "z" + p["name"]
    g["panels"].reverse()
    for a, b, _ in g["stitches"]:
        a[0] = "z" + a[0]
        b[0] = "z" + b[0]
    assert torch.equal(x, encode(feature_bank(g)))
    g["stitches"] = [[b, a, f] for a, b, f in g["stitches"]][::-1]
    rev = encode(feature_bank(g))
    assert torch.equal(x, rev.flip([0, 1]))
    m = Reader().eval()
    assert torch.allclose(m(x), m(rev).flip(0)[:, SWAP], atol=1e-6)
    assert decisions(
        torch.tensor([[0.0, 3, 3, 0, 0], [0.0, 0, 0, 4, 4], [0.0, 2, 3, 0, 0]])
    ).tolist() == [0, 0, 2]


def test_cyclic_shift_and_geometry_label_control():
    g = drawing()
    x = encode(feature_bank(g))
    for p in g["panels"]:
        p["verts"] = p["verts"][1:] + p["verts"][:1]
    for a, b, _ in g["stitches"]:
        a[1] = (a[1] - 1) % 4
        b[1] = (b[1] - 1) % 4
    assert torch.equal(x, encode(feature_bank(g)))
    assert measured(feature_bank(g)) == [t[0] for t in reference_measure(g)]
    g["stitches"].append(g["stitches"][0])
    with pytest.raises(ValueError):
        feature_bank(g)
