"""Train local classifiers with an incidence-preserving dual update."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from decode_boundary_bundles import Decoder
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from scipy.sparse import csr_matrix
from seam_fragments import signature
from train_anchored_links import fit_one as replay
from train_typed_links import (
    ARMS,
    SEED,
    Slots,
    backbone,
    batches,
    order_hash,
    pool,
    protocol,
    refine,
    train_rows,
)

ARMS_PLUS = (*ARMS, "batch")
SPEC = Path("docs/port-prices.md")
ORIGINAL = "38e0e406ce83b0d32697c935af435df758d33d3d350c087a23ce65e40b5a8623"


class Incidence:
    def __init__(self, decoder):
        a = decoder.A[decoder.start :].tocoo()
        if set(a.data) != {-1, 1}:
            raise ValueError("Invalid port entries")
        self.n, self.m = a.shape
        count = np.bincount(a.col, minlength=self.m)
        d = np.zeros(self.n, dtype=int)
        np.maximum.at(d, a.row, count[a.col])
        if min(d) < 1 or any(
            len(np.unique(a.row[a.data == s])) != self.n for s in (1, -1)
        ):
            raise ValueError("Missing opposite endpoint evidence")
        self.degree = torch.from_numpy(d)
        self.source = torch.from_numpy(a.col.astype(np.int64))
        self.dest = torch.from_numpy((a.row + (a.data < 0) * self.n).astype(np.int64))

    def transfer(self, z, group, parent, batch=False):
        # First compute probabilities from the original unshifted local classifiers.
        g = group.expand_as(z)
        norm = pool(z, group, int(group[-1]) + 1)
        prob = torch.exp(z - norm.gather(1, g))
        if batch:
            prob = prob.mean(0, keepdim=True)
        mass = prob.new_zeros((len(prob), self.m)).index_add_(1, parent, prob)
        values = mass.T.contiguous().index_select(0, self.source)
        occ = values.new_zeros((2 * self.n, len(prob))).index_add_(0, self.dest, values)
        p, q = occ.chunk(2)
        price = (
            (p.clamp_min(1e-20).log() - q.clamp_min(1e-20).log())
            / (2 * self.degree[:, None])
        ).clamp(-3, 3)
        paid = torch.cat([-price, price], 0).index_select(0, self.dest)
        delta = paid.new_zeros((self.m, len(prob))).index_add_(0, self.source, paid)
        return z + delta.T.index_select(1, parent), p, q, price


def cost(z, group, parent, t, marginal):
    norm = pool(z, group, t.shape[1])
    value = pool(z, parent, int(parent[-1]) + 1) if marginal else z
    return (norm - value.gather(1, t)).sum(1)


def fit_one(x, y, offsets, orig, seed, arm, incidence):
    torch.manual_seed(seed)
    model = Slots(x.size(1), [range(j) for j in orig["width"]])
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    orders = orig["orders"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    parent = torch.tensor(orig["parent"])
    hist = []
    for epoch, check in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != check:
            raise ValueError("Different batches")
        total = 0
        for idx in chunks:
            opt.zero_grad(set_to_none=True)
            raw = model.net(x[idx])
            adj, p, q, price = incidence.transfer(
                raw, model.group, parent, arm == "batch"
            )
            per = cost(adj, model.group, parent, y[idx], arm == "marginal")
            loss = per.mean()
            if orig["n"] == 128 or total == 0:
                with torch.no_grad():
                    before = cost(raw, model.group, parent, y[idx], arm == "marginal")
                    if arm == "batch":
                        before, per = before.mean(), per.mean()
                    d = incidence.degree[:, None]
                    bound = (
                        (p * torch.expm1(-d * price) + q * torch.expm1(d * price)) / d
                    ).sum(0)
                    if torch.any(bound > 0.0001) or torch.any(
                        per - before > bound + 0.001
                    ):
                        raise ValueError("Upper bound increased")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        hist.append(total / orig["n"])
        print(seed, arm, epoch + 1, hist[-1], flush=True)
    return model.state_dict(), hist


def run(features, data, serial, plain, paired, root, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    private(root)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    part = "first" if first else "all"
    src = root / "typed_fit"
    out = root / "port_price_fit"
    out.mkdir(exist_ok=True)
    srcmeta = protocol(data, plain, cfg)
    m = read(src / part / "done.json")
    if not (
        digest(src / "all/done.json") == ORIGINAL
        and srcmeta == read(src / "protocol.json")
        and digest(src / "protocol.json") == m["source"]
        and m["n"] == (128 if first else 10000)
        and (first or m["orders"] == cfg["orders"])
        and digest(data / "program.npy")
        == read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Original inputs missing")
    stamp = {
        "code": digest(Path(__file__)),
        "helpers": {
            **srcmeta["helpers"],
            **signature(
                (
                    "train_typed_links",
                    "train_anchored_links",
                    "train_aligned_quotas",
                    "decode_boundary_bundles",
                    "propose_bundle_graphs",
                )
            ),
        },
        "plan": digest(SPEC),
        "seed": SEED,
        "original": [digest(src / s / "done.json") for s in ("first", "all")],
        "paired": cfg["paired"],
    }
    record_json(out / "protocol.json", stamp)
    h = digest(out / "protocol.json")
    if not first and read(out / "first/done.json")["source"] != h:
        raise ValueError("Different pilot")
    keys, vocab, y, offsets = train_rows(data, paired, cfg, m["n"])
    with np.load(data / "shapes.npz", allow_pickle=False) as s:
        bank, width, parent, targets, stats = refine(
            keys,
            vocab,
            y,
            offsets,
            s["steps"][:, 0],
            np.load(data / "program.npy", allow_pickle=False),
        )
    if json.loads(json.dumps([keys, vocab, bank, width, parent.tolist(), stats])) != [
        m[k] for k in ("keys", "vocab", "bank", "width", "parent", "stats")
    ]:
        raise ValueError("Changed label space")
    decoder = Decoder(keys, vocab)
    incidence = Incidence(decoder)
    # Verify every training assignment against independent exact cover rows.
    ids = y.numpy()
    on = csr_matrix(
        (
            np.ones(ids.size),
            (np.repeat(np.arange(len(ids)), ids.shape[1]), ids.ravel()),
        ),
        shape=(len(ids), incidence.m),
    )
    if (on @ decoder.A[decoder.start :].T).count_nonzero():
        raise ValueError("Unbalanced training structure")
    counts = {
        "ports": incidence.n,
        "edges": len(incidence.dest),
        "options": incidence.m,
        "max_d": int(incidence.degree.max()),
    }
    print(counts, flush=True)
    path = out / part
    path.mkdir(exist_ok=True)
    if first:
        for arm in ARMS:
            state, hist = replay(
                x,
                targets[arm],
                offsets,
                m,
                SEED,
                arm,
                torch.ones_like(y, dtype=torch.float32),
            )
            p = src / part / (arm + ".pt")
            expected = torch.load(p, map_location="cpu", weights_only=True)
            if (
                digest(p) != m["fits"][arm]["hash"]
                or hist != m["fits"][arm]["loss"]
                or not all(torch.equal(state[k], expected[k]) for k in expected)
            ):
                raise ValueError("Failed uniform pilot")
    fits = {}
    for method in ARMS_PLUS:
        arm = "typed" if method == "batch" else method
        p = path / (method + ".pt")
        token = method
        receipt = path / (method + ".json")
        if receipt.exists():
            rec = read(receipt)
            if (
                rec["source"] != h
                or rec["hash"] != digest(p)
                or rec["weights"] != token
                or len(rec["loss"]) != len(m["orders"])
            ):
                raise ValueError("Invalid state")
        else:
            state, hist = fit_one(
                x,
                targets[arm],
                offsets,
                m,
                SEED,
                method,
                incidence,
            )
            torch.save(state, p)
            rec = {"source": h, "hash": digest(p), "loss": hist, "weights": token}
            record_json(receipt, rec)
        fits[method] = rec
    record_json(
        path / "done.json", {"source": h, "n": m["n"], "fits": fits, "counts": counts}
    )
    print(digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
