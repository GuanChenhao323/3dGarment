import itertools

import numpy as np
import torch
from predict_panel_blocks import blocks, consensus, optimize
from propose_bundle_graphs import Search

from tests.test_ordered_dictionary import library


def test_stratified_permutation():
    names = list("abcdefg")
    keys = [(p,) for p in names] + list(
        itertools.combinations_with_replacement(names, 2)
    )
    picks = np.arange(len(keys)) % 3
    shown = np.arange(len(keys)) % 2 == 0
    z = blocks(keys, picks, shown, 114)
    a, b = z["block"], z["random"]
    assert np.array_equal(b, blocks(keys, picks, shown, 114)["random"])
    assert not np.array_equal(a, b)
    assert np.array_equal(a.sum(0), b.sum(0))
    assert np.array_equal(a.sum(0), [len(set(k)) for k in keys])
    for yes, active, n in itertools.product((0, 1), (0, 1), (1, 2)):
        which = [
            i
            for i, k in enumerate(keys)
            if shown[i] == yes and bool(picks[i]) == active and len(set(k)) == n
        ]
        assert np.array_equal(a[:, which].sum(1), b[:, which].sum(1))


def test_no_self_evidence_and_averaged_logits():
    class Net:
        group = torch.tensor([0, 1, 2, 3, 3, 4, 5])

        def __call__(self, x, labels, visible):
            return (
                (labels * visible)
                .float()
                .sum(1, keepdim=True)
                .expand(-1, len(self.group))
            )

    keys = [("a",), ("b",), ("c",), ("a", "b"), ("b", "c"), ("a", "a")]
    labels = np.arange(1, len(keys) + 1)
    shown = np.ones(len(keys), bool)
    for which, mask in blocks(keys, labels, shown, 1).items():
        net = Net()
        z = consensus(net, torch.zeros(3), labels, shown, mask)
        for g, k in enumerate(keys):
            later = labels.copy()
            later[g] += 100
            v = consensus(net, torch.zeros(3), later, shown, mask)
            assert torch.equal(v[net.group == g], z[net.group == g])
            if which == "block":
                expected = np.mean(
                    [
                        sum(n for n, s in zip(labels, keys, strict=True) if p not in s)
                        for p in set(k)
                    ]
                )
                assert (z[net.group == g] == expected).all()


def test_pruned_solver_against_direct_enumeration():
    lib = library()
    d = Search(lib.dec.keys, lib.dec.vocab)
    feasible = []
    for choices in itertools.product(*(range(len(v)) for v in d.vocab)):
        idx = d.offsets[:-1] + choices
        y = d.A @ np.isin(d.ind, idx).astype(float)
        if np.all((y >= d.lo) & (y <= d.hi)):
            feasible.append(idx)
    assert len(feasible) > 1
    rng = np.random.default_rng(6)
    for base in feasible:
        z = rng.normal(0, 10, len(d.ind))
        result = optimize(d, {"picks": (base - d.offsets[:-1]).tolist()}, z)
        out = d.offsets[:-1] + result["picks"]
        assert np.isclose(z[out].sum(), max(z[t].sum() for t in feasible))
        assert result["fine"] <= result["bound"] + 1e-5
