"""Optimize estimated symmetric difference on individual predicted stitch events."""

import argparse
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from draw_forest_programs import batch
from draw_port_stream import checked
from local_choices import FROZEN
from plan_conditional_links import private
from plan_typed_links import attach
from predict_bundle_axis import addresses
from predict_stitch_program import digest, read
from scipy.sparse import csr_matrix
from seam_fragments import signature
from train_typed_links import FIT, Slots, backbone, protocol

SPEC = Path("docs/stitch-risk.md")


def canonical(code, flag):
    if code not in range(7) or flag not in range(4):
        raise ValueError("Unknown code")
    return 1 + ((code - 1) ^ 1) if code and flag >= 2 else code


def events(dec, bank):
    addr = []
    typed = []
    for h, items in enumerate(bank):
        g = dec.groups[h]
        option = dec.vocab[g][h - dec.offsets[g]]
        if not items:
            if len(dec.keys[g]) == 2 and option:
                raise ValueError("Missing vector")
            addr.append([])
            typed.append([])
            continue
        for codes, _, _ in items:
            a = []
            b = []
            for (i, j, f), c in zip(option, codes, strict=True):
                token = (int(g), i, j, f % 2)
                a.append(token)
                b.append((*token, canonical(c, f)))
            if len(set(a)) != len(a):
                raise ValueError("Duplicated stitch")
            addr.append(a)
            typed.append(b)
    return addr, typed


def matrix(rows):
    indices = {}
    pos = []
    ptr = [0]
    for row in rows:
        pos.extend(indices.setdefault(k, len(indices)) for k in row)
        ptr.append(len(pos))
    return csr_matrix((np.ones(len(pos)), pos, ptr), shape=(len(rows), len(indices)))


class Estimate:
    def __init__(self, dec, m):
        self.dec = dec
        self.a, self.t = map(matrix, events(dec, m["bank"]))
        self.start = np.cumsum([0] + [max(1, len(v)) for v in m["bank"]])
        self.parent = np.asarray(m["parent"])
        if not np.array_equal(np.repeat(dec.ind, np.diff(self.start)), self.parent):
            raise ValueError("Classifier order")
        self.multi = np.flatnonzero(np.diff(self.start) > 1)
        self.n = np.diff(self.a.indptr)
        self.groups = dec.groups[self.parent]
        self.gstart = self.start[dec.offsets[:-1]]

    def scores(self, raw):
        z = np.asarray(raw, dtype=float)
        if z.shape != self.parent.shape or not np.isfinite(z).all():
            raise ValueError("Different head")
        p = np.exp(z - np.logaddexp.reduceat(z, self.gstart)[self.groups])
        a = self.a @ (self.a.T @ p)
        t = self.t @ (self.t.T @ p)
        if np.any(t > a + 1e-10) or np.any(a > self.n + 1e-10):
            raise ValueError("Invalid support")
        by = self.start[:-1].copy()
        for h in self.multi:
            i, j = self.start[h : h + 2]
            if not np.allclose(a[i:j], a[i], atol=1e-12, rtol=0):
                raise ValueError("Operation changed address")
            top = np.flatnonzero(t[i:j] == t[i:j].max()) + i
            by[h] = top[np.argmax(z[top])]
        addr = (2 * a - self.n)[by]
        joint = (a + t - self.n)[by]
        for g in np.flatnonzero(self.dec.panels):
            i, j = self.dec.offsets[g : g + 2]
            prior = p[self.start[i:j]]
            addr[i:j] = prior + 1 - prior[0]
            addr[i] = 2 * prior[0]
            joint[i:j] = addr[i:j]
        return addr, joint, by - self.start[:-1]


def bind(dec, v, m, scores, choice=None):
    if "actions" not in v:
        return v
    out = attach(dec, v, m["bank"], scores)
    for h, j, _ in addresses(out, m):
        if choice is not None and j != choice[h]:
            raise ValueError("Selected different instruction")
    return out


@torch.no_grad()
def run(features, data, serial, plain, root, first, replay):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    base, files = inputs(root / "plans", "all", "plan_conditional_links")
    fit = root / "typed_fit"
    src = fit / "all"
    m = read(src / "done.json")
    old = read(root.parent / "fit/all/done.json")
    if not (
        protocol(data, plain, cfg) == read(fit / "protocol.json")
        and m["source"] == digest(fit / "protocol.json")
        and m["n"] == 10000
        and m["orders"] == cfg["orders"]
        and len(x) == 500
        and base["paired"] == cfg["paired"]
        and base["fit"] == FIT == digest(root.parent / "fit/all/done.json")
        and old["keys"] == m["keys"]
        and old["vocab"] == m["vocab"]
    ):
        raise ValueError("Different training or features")
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in choices]
        for k, choices in zip(keys, m["vocab"], strict=True)
    ]
    decoder = Decoder(keys, vocab)
    parent = torch.tensor(m["parent"])

    baseline, prior = inputs(root / "typed_draw", "all", "plan_typed_links")
    if digest(root / "typed_draw/all/done.json") != FROZEN[0] or baseline[
        "fit"
    ] != digest(src / "done.json"):
        raise ValueError("Different original")
    model = Slots(x.size(1), [range(j) for j in m["width"]])
    p = src / "typed.pt"
    if digest(p) != m["fits"]["typed"]["hash"] or not np.array_equal(
        decoder.groups[parent.numpy()], model.group.numpy()
    ):
        raise ValueError("Wrong model")
    model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    model.eval()
    scores = torch.cat([model.net(x[:112]), model.net(x[112:])]).numpy()
    estimator = Estimate(decoder, m)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "fit": baseline["fit"],
        "spec": digest(SPEC),
        "original": FROZEN[0],
        "paired": cfg["paired"],
        "helpers": {
            **baseline["helpers"],
            **signature(
                (
                    "plan_typed_links",
                    "predict_bundle_axis",
                    "decode_boundary_bundles",
                    "draw_forest_programs",
                    "train_typed_links",
                )
            ),
        },
    }

    def one(i):
        name = f"case_{i:03d}.json"
        prior_row = checked(root / "typed_draw", prior, i)
        if prior_row["input"] != files[name]:
            raise ValueError("Unpaired")
        old = prior_row["plans"]["typed"]
        raw = scores[i - 1]
        if bind(decoder, old, m, raw) != old:
            raise ValueError("Changed original")
        addr, joint, j = estimator.scores(raw)
        selected = np.zeros_like(raw)
        selected[estimator.start[:-1] + j] = 1.0
        a = decoder.decode(addr)["joint"]
        b = a if np.array_equal(joint, addr) else decoder.decode(joint)["joint"]
        return {
            "input": prior[name],
            "plans": {
                "base_typed": old,
                "address": bind(decoder, a, m, raw),
                "read": bind(decoder, a, m, selected, j),
                "joint": bind(decoder, b, m, selected, j),
            },
        }

    batch(root / "stitch_risk_draw", stamp, first, one, replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
