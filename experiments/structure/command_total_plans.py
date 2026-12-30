"""Aggregate refinement mass by type and decode a distribution over two totals."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from plan_typed_links import attach
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import boundary_command_support as parent

pred = parent.pred
store = parent.store
STUDY = "command_total_plans"
SPEC = Path("docs/command-total-decoding.md")


def combine(menus):
    """Return log total mass and best ordered vector path at every attainable count."""
    states = {(0, 0): (0.0, 0.0, ())}
    for options in menus:
        new = {}
        for (g, e), (mass, best, path) in states.items():
            for j, (dg, de, score, _) in enumerate(options):
                key = (g + dg, e + de)
                old, high, ix = new.get(key, (-np.inf, -np.inf, ()))
                likelihood = best + score
                candidate = path + (j,)
                if likelihood > high or (likelihood == high and candidate < ix):
                    high, ix = likelihood, candidate
                new[key] = (float(np.logaddexp(old, mass + score)), high, ix)
        states = new
    if not states or not np.isclose(
        np.logaddexp.reduce([v[0] for v in states.values()]), 0, atol=1e-8
    ):
        raise ValueError("Probability mass lost")
    return states


def menu(entries, values):
    if not entries or len(entries) != len(values) or not np.isfinite(values).all():
        raise ValueError("Missing refinement")
    z = np.array(values, dtype=float, copy=True)
    z -= np.logaddexp.reduce(z)
    groups = {}
    for i, (types, _, _) in enumerate(entries):
        pattern = tuple(0 if c == 0 else 1 if c <= 2 else 2 for c in types)
        groups.setdefault(pattern, []).append(i)
    return [
        (
            t.count(2),
            t.count(1),
            float(np.logaddexp.reduce(z[ix])),
            max(ix, key=z.__getitem__),
        )
        for t, ix in groups.items()
    ]


def paths(menus):
    distribution = combine(menus)
    winner = max(sorted(distribution), key=lambda k: distribution[k][0])
    local = tuple(
        max(range(len(opts)), key=lambda j, s=opts: s[j][2]) for opts in menus
    )
    if not np.isclose(
        sum(opts[j][2] for opts, j in zip(menus, local, strict=True)),
        max(v[1] for v in distribution.values()),
    ):
        raise ValueError("Local MAP mismatch")
    return local, winner, distribution


class Reader:
    def __init__(self, m):
        keys = list(map(tuple, m["keys"]))
        self.bank = m["bank"]
        self.starts = np.cumsum([0, *[max(1, len(s)) for s in self.bank]])
        vocab = [
            [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
            for k, s in zip(keys, m["vocab"], strict=True)
        ]
        self.dec = SimpleNamespace(
            keys=keys, vocab=vocab, offsets=np.cumsum([0, *map(len, vocab)])
        )

    def active(self, plan):
        return [int(i) for i in self.dec.offsets[:-1] + plan["picks"] if self.bank[i]]

    def extract(self, plan, z):
        v = attach(self.dec, plan, self.bank, z)
        if any(plan[k] != v[k] for k in ("operations", "mode", "slots", "stitches")):
            raise ValueError("Command replay drift")
        return [
            z[self.starts[i] : self.starts[i + 1]].tolist() for i in self.active(plan)
        ]

    def options(self, plan, logits):
        return [
            menu(self.bank[i], z)
            for i, z in zip(self.active(plan), logits, strict=True)
        ]

    def emit(self, plan, choices):
        z = np.zeros(self.starts[-1])
        for i, j in zip(self.active(plan), choices, strict=True):
            if not 0 <= j < len(self.bank[i]):
                raise ValueError("Invalid refinement")
            z[self.starts[i] + j] = 1
        p = attach(self.dec, plan, self.bank, z)
        if any(plan[k] != p[k] for k in ("mode", "slots", "stitches")):
            raise ValueError("Changed input")
        return p["operations"]

    def expand(self, plan, menus, path):
        return self.emit(plan, [m[j][3] for m, j in zip(menus, path, strict=True)])

    def infer(self, plan, logits):
        menus = self.options(plan, logits)
        local, count, states = paths(menus)
        return {
            "logits": logits,
            "type": self.expand(plan, menus, local),
            "totals": self.expand(plan, menus, states[count][2]),
            "counts": list(count),
        }


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m, bank, paired = pred.load_bank(
        root, features, data, serial, plain, tower, cells, parent.FIT
    )
    cfg = read(root / pred.STUDY / "protocol.json")
    if (
        cfg["paired"] != paired
        or cfg["fit"] != parent.FIT
        or digest(root / "regional_fit/all/done.json") != pred.dec.FIT
    ):
        raise ValueError("Source drift")
    reader = Reader(m)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": {pred.STUDY: parent.PLANS},
        "paired": paired,
        "fit": parent.FIT,
        "modules": [digest(Path(x.__file__)) for x in (pred, pred.fit, store, parent)],
        "helpers": signature(
            ("plan_typed_links", "read_bundle_roles", "decode_regional_programs")
        ),
    }

    def generate(i, items, sig):
        plan = items[0]["plans"]["joint"]
        return reader.infer(plan, reader.extract(plan, bank["joint"][0][i - 1]))

    store.stage(root, STUDY, tag, full, published, generate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in pred.fit.height.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
