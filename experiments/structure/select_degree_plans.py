"""Select from seven intact image plans without accessing the grade archives."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import predict_degree_counts as pred
from experiments.structure import predict_incident as prev

store = pred.store
STUDY = "degree_selection"
SPEC = Path("docs/degree-selection.md")
ARMS = ("height", "repeat", "address", "incident", "slot", "mean", "count")
MODES = ("structure", "joint", "profile")
ARCHIVES = {
    pred.prior.STUDY: pred.CONTROL,
    prev.STUDY: "c9a68c015e5c4d323ffdebe0c547d9bdbb7551a6f53e8237f286046a5240fadb",
    pred.STUDY: "e3881164dfc656a1a48d4c3dc7493573128541dd9bc2efb9d0900d72c377507b",
}


class Selector:
    def __init__(self, keys, vocab):
        self.width = np.array(list(map(len, vocab)))
        self.start = self.width.cumsum() - self.width
        self.degree = np.array(
            [
                sum(v) if len(k) == 1 and v else -1
                for k, s in zip(keys, vocab, strict=True)
                for v in s
            ]
        )
        self.threshold = np.arange(self.degree.max() + 1)
        self.panels = np.array([i for i, k in enumerate(keys) if len(k) == 1])
        self.flags = torch.tensor(
            self.degree[:, None] >= self.threshold, dtype=torch.float64
        )

    def forecast(self, logits):
        """Input is model x image x pooled option. Return mean NLL and mixture CDF."""
        z = torch.as_tensor(logits, dtype=torch.float64)
        if (
            z.ndim != 3
            or z.shape[-1] != len(self.degree)
            or not torch.isfinite(z).all()
        ):
            raise ValueError("Invalid logits")
        loss = torch.empty_like(z)
        for a, w in zip(self.start, self.width, strict=True):
            loss[:, :, a : a + w] = -z[:, :, a : a + w].log_softmax(-1)
        cols = []
        for j in self.panels:
            a = self.start[j]
            b = a + self.width[j]
            cols.append(torch.exp(-loss[:, :, a:b]) @ self.flags[a:b])
        p = torch.stack(cols, -1)
        if p.max() > 1 + 1e-12:
            raise ValueError("Probability overflow")
        cdf = pred.fit.loss.distribution(p.clamp(0, 1)).cumsum(-1)
        if not torch.allclose(
            cdf[..., -1], torch.ones_like(cdf[..., -1]), rtol=0, atol=1e-10
        ):
            raise ValueError("Lost probability")
        return loss.mean(0).numpy(), cdf[..., :-1].mean(0).numpy()

    def choose(self, picks, nll, cdf):
        if (
            picks.shape != (len(ARMS), len(self.width))
            or np.any(picks < 0)
            or np.any(picks >= self.width)
        ):
            raise ValueError("Invalid choices")
        ids = picks + self.start
        counts = (self.degree[ids][:, :, None] >= self.threshold).sum(1)
        step = np.arange(len(self.panels)) >= counts[:, :, None]
        structure = nll[ids].sum(1)
        profile = np.square(cdf - step).sum((1, 2))
        costs = {
            "structure": structure,
            "profile": profile,
            "joint": structure + profile,
        }
        if not np.isfinite(list(costs.values())).all():
            raise ValueError("Nonfinite scores")
        return {
            "select": {k: ARMS[int(costs[k].argmin())] for k in MODES},
            "costs": {k: v.tolist() for k, v in costs.items()},
            "distinct": len(set(map(tuple, picks))),
        }


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, full, published):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    scores = {}
    weights = {}
    metadata = paired = None
    for module in (prev, pred):
        tag = read(root / module.STUDY / "protocol.json")
        if tag["code"] != digest(Path(module.__file__)) or tag["spec"] != digest(
            module.fit.SPEC
        ):
            raise ValueError("Planner drift")
        weights[module.STUDY] = tag["fit"]
        m, bank, signature = module.load_bank(
            root, features, data, serial, plain, tower, cells, tag["fit"]
        )
        if signature != tag["paired"]:
            raise ValueError("Different inputs")
        if scores and (
            m != metadata
            or paired != signature
            or not all(
                np.array_equal(x, y)
                for x, y in zip(scores["height"], bank["height"], strict=True)
            )
        ):
            raise ValueError("Mismatched planner states")
        metadata, paired = m, signature
        scores.update(bank)
    if set(scores) != set(ARMS):
        raise ValueError("Missing predictor")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "paired": paired,
        "weights": weights,
        "modules": [
            digest(Path(q.__file__))
            for q in (pred, prev, pred.fit.loss, pred.dec, pred.prior, store)
        ],
    }
    sel = Selector(metadata["keys"], metadata["vocab"])
    n = 500 if full else 8
    logits = np.stack([scores[k][1][:n] for k in ARMS])
    forecast = [sel.forecast(logits[:, j : j + 16]) for j in range(0, n, 16)]
    nll, cdf = (np.concatenate(v) for v in zip(*forecast, strict=True))

    def generate(i, items, sig):
        height, old, new = items
        if any(
            v["input"][pred.prior.STUDY] != sig[pred.prior.STUDY] for v in (old, new)
        ):
            raise ValueError("Misaligned plans")
        plans = {"height": height["plans"]["height"], **old["plans"], **new["plans"]}
        picks = np.array([plans[k]["picks"] for k in ARMS])
        return sel.choose(picks, nll[i - 1], cdf[i - 1])

    store.stage(root, STUDY, tag, full, published, generate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in pred.fit.height.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
