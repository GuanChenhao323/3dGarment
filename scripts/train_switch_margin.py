"""Compare feasible local edits within the original typed-link training loop."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from draw_port_components import components, footprint
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import Search
from seam_fragments import signature
from torch.nn.functional import normalize
from train_typed_links import (
    ARMS,
    SEED,
    Slots,
    backbone,
    batches,
    marginal_loss,
    order_hash,
    pool,
    protocol,
    refine,
    train_rows,
)


def menus(x, y, offsets, dec):
    ports = footprint(dec)
    lower = dec.lo[len(dec.keys) : dec.start]
    upper = dec.hi[len(dec.keys) : dec.start]
    limits = dec.A[len(dec.keys) : dec.start, :].toarray()
    rows = y.numpy()
    result = [None] * len(y)
    for batch in batches(offsets, 0):
        q = normalize(x[batch], dim=-1)
        sim = (q @ q.T).numpy()
        np.fill_diagonal(sim, -np.inf)
        for i, row in enumerate(batch):
            base = rows[row]
            choices = set()
            sums = limits[:, base].sum(1)
            for j in np.argsort(-sim[i], kind="stable")[: min(8, len(batch) - 1)]:
                _, parts = components(base, rows[batch[j]], ports, dec.panels)
                for part in parts:
                    if part in choices:
                        continue
                    g, new = np.asarray(part).T
                    old = base[g]
                    if not (dec.classes[new] != dec.classes[old]).any():
                        continue
                    value = sums + (limits[:, new] - limits[:, old]).sum(1)
                    if np.all((lower <= value) & (value <= upper)):
                        choices.add(part)
            result[row] = tuple(sorted(choices))
    return result


def pack(rows):
    owner = []
    changes = []
    for i, parts in enumerate(rows):
        for edit in parts:
            changes.extend((i, len(owner), g, v) for g, v in edit)
            owner.append(i)
    return torch.tensor(owner, dtype=torch.long), torch.tensor(
        changes, dtype=torch.long
    ).reshape(-1, 4).T.contiguous()


def violations(logits, targets, packed):
    owner, (i, edit, g, new) = packed
    delta = logits[i, new] - logits[i, targets[i, g]] + 1.0
    sums = logits.new_zeros(len(owner)).scatter_add_(0, edit, delta)
    return logits.new_zeros(len(logits)).scatter_reduce_(0, owner, sums, "amax").relu()


def fit_one(x, y, offsets, orig, seed, arm, menus, weight):
    torch.manual_seed(seed)
    model = Slots(x.size(1), [range(j) for j in orig["width"]])
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    orders = orig["orders"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    parent = torch.tensor(orig["parent"])
    hist = []
    extra = []
    saved = []
    model.net.register_forward_hook(lambda module, args, out: saved.append(out))
    for epoch, check in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != check:
            raise ValueError("Different batches")
        total = active = margin = 0
        for idx in chunks:
            opt.zero_grad(set_to_none=True)
            loss = (
                marginal_loss(model, x[idx], y[idx], parent, len(orig["bank"]))
                if arm == "marginal"
                else model.loss(x[idx], y[idx])
            )
            z = saved.pop()
            merged = pool(z, parent, len(orig["bank"]))
            target = y[idx] if arm == "marginal" else parent[y[idx]]
            gaps = violations(merged, target, pack([menus[j] for j in idx]))
            active += int((gaps > 0).sum())
            margin += float(gaps.detach().sum())
            if weight:
                loss = loss + weight * gaps.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        hist.append(total / orig["n"])
        extra.append({"active": active, "margin": margin / orig["n"]})
        print(seed, arm, epoch + 1, hist[-1], flush=True)
    return model.state_dict(), hist, extra


def run(features, data, serial, plain, paired, root, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    private(root)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    part = "first" if first else "all"
    src = root / "typed_fit"
    out = root / "switch_margin_fit"
    out.mkdir(exist_ok=True)
    srcmeta = protocol(data, plain, cfg)
    m = read(src / part / "done.json")
    if not (
        srcmeta == read(src / "protocol.json")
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
                    "draw_port_components",
                    "decode_boundary_bundles",
                    "propose_bundle_graphs",
                )
            ),
        },
        "plan": digest(Path("docs/switch-margin.md")),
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
    options = menus(x, y, offsets, Search(keys, vocab))
    counts = {
        "menu": hashlib.sha256(
            json.dumps(options, separators=(",", ":")).encode()
        ).hexdigest(),
        "covered": sum(map(bool, options)),
        "edits": sum(map(len, options)),
        "terms": sum(len(c) for row in options for c in row),
    }
    print(counts, flush=True)
    path = out / part
    path.mkdir(exist_ok=True)
    fits = {}
    for weight in (0, 1) if first else (1,):
        for arm in ARMS:
            f = path / (arm + ".pt")
            receipt = path / (arm + ".json")
            if weight and receipt.exists():
                rec = read(receipt)
                if (
                    rec["source"] != h
                    or rec["hash"] != digest(f)
                    or rec["menu"] != counts["menu"]
                    or len(rec["loss"]) != len(m["orders"])
                ):
                    raise ValueError("Invalid saved arm")
                fits[arm] = rec
                continue
            state, history, extra = fit_one(
                x, targets[arm], offsets, m, SEED, arm, options, weight
            )
            if weight == 0:
                fit_file = src / part / (arm + ".pt")
                orig = torch.load(fit_file, map_location="cpu", weights_only=True)
                if not (
                    digest(fit_file) == m["fits"][arm]["hash"]
                    and history == m["fits"][arm]["loss"]
                    and orig.keys() == state.keys()
                    and all(torch.equal(state[k], orig[k]) for k in state)
                ):
                    raise ValueError("Original model failed to replay")
                continue
            torch.save(state, f)
            fits[arm] = {
                "source": h,
                "hash": digest(f),
                "loss": history,
                "margin": extra,
                "menu": counts["menu"],
            }
            record_json(receipt, fits[arm])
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
