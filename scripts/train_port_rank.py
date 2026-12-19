"""Learn to distinguish a training design from balanced structural switches."""

import argparse
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import train_rows
from draw_port_components import collect, footprint
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_frozen_vision import checksum
from propose_bundle_graphs import Search
from seam_fragments import signature
from torch.nn.functional import normalize
from train_anonymous import SEED, batches
from train_pair_readout import backbone
from train_regional_programs import parameters
from train_remaining_counts import order_hash
from train_typed_links import Slots, pool, protocol

from sewable.gen.stitch_program import compact

SPEC = Path("docs/port-ranking.md")
READERS = ("local", "whole", "component")


def neighbors(x):
    z = normalize(x, dim=1)
    ids = []
    for i in range(0, len(x), 256):
        sim = (z[i : i + 256] @ z.T).numpy()
        r = np.arange(len(sim))
        sim[r, r + i] = -np.inf
        ids.append(np.argsort(-sim, axis=1, kind="stable")[:, :8])
    order = np.vstack(ids)
    if len(x) < 9 or np.any(order == np.arange(len(x))[:, None]):
        raise ValueError("Self in neighbor bank")
    return order


def changes(base, parts, dec, limits):
    out = set()
    for change in parts:
        g, j = np.array(change).T
        ids = base.copy()
        ids[g] = j
        total = limits[:, ids].sum(1)
        if np.any(total < dec.lo[len(dec.keys) : dec.start]) or np.any(
            total > dec.hi[len(dec.keys) : dec.start]
        ):
            continue
        old, new = dec.codes[base[g]], dec.codes[j]
        out.add(
            tuple((int(a), int(b)) for a, b in zip(old, new, strict=True) if a != b)
        )
    out.discard(())
    return sorted(out)


def pack(rows):
    # Pack all category differences for each anchor, grouped by alternative.
    longest = max(1, max(sum(map(len, r)) for r in rows))
    width = max(1, max(map(len, rows)))
    arr = np.zeros((3, len(rows), longest), dtype=np.int64)
    mask = np.zeros((len(rows), width + 1), dtype=bool)
    for i, row in enumerate(rows):
        mask[i, : len(row) + 1] = True
        pos = 0
        for j, edit in enumerate(row, 1):
            for a, b in edit:
                arr[:, i, pos] = (a, b, j)
                pos += 1
    return torch.from_numpy(arr), torch.from_numpy(mask)


def contrast(z, ops, valid):
    a, b, j = ops.unbind(0)
    diff = z.gather(1, b) - z.gather(1, a)
    scores = z.new_zeros(valid.shape).scatter_add(1, j, diff)
    return scores.masked_fill(~valid, -torch.inf).logsumexp(1).mean()


def prepare(x, y, dec):
    ids = neighbors(x)
    ports = footprint(dec)
    limits = dec.A[len(dec.keys) : dec.start, :].toarray()
    store = {"component": [], "whole": []}
    for a, ns in zip(y, ids, strict=True):
        local, whole, _ = collect(a, y[ns], dec, ports)
        for name, opts in (("component", local), ("whole", whole)):
            store[name].append(changes(a, opts, dec, limits))
    packed = {k: pack(v) for k, v in store.items()}
    info = {
        k: {
            "negatives": sum(map(len, v)),
            "empty": sum(not row for row in v),
            "packed": [checksum(w.numpy()) for w in packed[k]],
        }
        for k, v in store.items()
    }
    return packed, dict(neighbors=checksum(ids), **info)


def train_one(x, y, width, orders, offsets, extra, path):
    torch.manual_seed(SEED)
    model = Slots(x.size(1), [range(w) for w in width])
    init = parameters(model)
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, check in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != check:
            raise ValueError("Changed training order")
        sums = np.zeros(2)
        for idx in chunks:
            opt.zero_grad(set_to_none=True)
            z = model.net(x[idx])
            basic = (
                (pool(z, model.group, y.shape[1]) - z.gather(1, y[idx])).sum(1).mean()
            )
            aux = (
                contrast(z, extra[0][:, idx], extra[1][idx])
                if extra
                else z.new_zeros(())
            )
            (basic + aux).backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            sums += np.array([basic.item(), aux.item()]) * len(idx)
        sched.step()
        history.append((sums / len(x)).tolist())
        print(path.stem, epoch + 1, history[-1], flush=True)
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if any(not torch.equal(v, saved[k]) for k, v in model.state_dict().items()):
            raise ValueError("Changed fit")
    else:
        with path.open("xb") as f:
            torch.save(model.state_dict(), f)
    return {"initial": init, "weights": digest(path), "history": history}


def stamp(root, data, plain, cfg):
    return {
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "boundary_bundles",
                "train_typed_links",
                "train_pair_readout",
                "draw_port_components",
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "train_anonymous",
                "train_aligned_quotas",
                "train_remaining_counts",
                "project_frozen_vision",
                "train_regional_programs",
            )
        ),
        "spec": digest(SPEC),
        "source": protocol(data, plain, cfg),
        "fit": digest(root / "typed_fit/all/done.json"),
    }


def run(features, data, serial, plain, paired, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    meta = stamp(root, data, plain, cfg)
    m = read(root / "typed_fit/all/done.json")
    if meta["source"] != read(root / "typed_fit/protocol.json") or len(x) != 10000:
        raise ValueError("Training source drift")
    folder = root / "port_rank_fit"
    folder.mkdir(exist_ok=True)
    record_json(folder / "protocol.json", meta)
    source = digest(folder / "protocol.json")
    if not first and read(folder / "first/done.json")["source"] != source:
        raise ValueError("Missing pilot")
    n = 128 if first else 10000
    keys, vocab, y, offsets = train_rows(data, paired, cfg, 10000)
    dec = Search(keys, vocab)
    if compact([keys, vocab]) != compact([m["keys"], m["vocab"]]):
        raise ValueError("Dictionary mismatch")
    x = x[:n]
    offsets = offsets[: n + 1]
    y = y.numpy()[:n]
    widths = [
        len(set(dec.codes[a:b]))
        for a, b in zip(dec.offsets[:-1], dec.offsets[1:], strict=True)
    ]
    if sum(widths) != 609 or dec.codes.max() != 608:
        raise ValueError("Wrong class inventory")
    orders = (
        [order_hash(batches(offsets, e)) for e in range(2)] if first else cfg["orders"]
    )
    packed, info = prepare(x, y, dec)
    print("negatives", info, flush=True)
    p = folder / ("first" if first else "all")
    p.mkdir(exist_ok=True)
    labels = torch.tensor(dec.codes[y])
    fits = {}
    for k in READERS:
        path = p / (k + ".pt")
        fits[k] = train_one(x, labels, widths, orders, offsets, packed.get(k), path)
    if len({v["initial"] for v in fits.values()}) != 1:
        raise ValueError("Changed initialization")
    record_json(
        p / "done.json",
        {
            "n": n,
            "source": source,
            "orders": orders,
            "widths": widths,
            "codes": dec.codes.tolist(),
            "fits": fits,
            "info": info,
        },
    )
    print(digest(p / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
