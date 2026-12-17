"""Kernel ridge prediction of joint 3 mm acceptance on all training vectors."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from bundle_neighbors import DRAW, FILES, TYPED, code, collect
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from partner_flags import normalized
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from program_capacity import labels
from read_bundle_roles import named_keys
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
from seam_fragments import signature
from train_pair_readout import backbone

from sewable.gen.stitch_program import expand

ARMS = ("typed", "frequency", "plan", "image", "joint", "shift")
PROTOCOL = Path("docs/context-kernel.md")


def candidates(bank, records):
    choices = {}
    for kinds, logs, _ in (*bank, *records):
        vec = [code(c, t) for c, t in zip(kinds, logs, strict=True)]
        key = tuple(tuple(x) if x else 0 for x in vec)
        choices.setdefault(key, vec)
    return list(choices.values())


def response(choices, records):
    """Each column is a complete vector. Keep the true ratio in the denominator."""
    types, logs, lengths = map(np.asarray, zip(*records, strict=True))
    y = np.ones((len(records), len(choices)), bool)
    for j, c in enumerate(types.T):
        kind = np.where(c > 4, c - 2, c)
        emitted = [v[j] for v in choices]
        z = np.array(
            [0 if not u else (1 if u[0] == "ease" else 3) + u[1] for u in emitted]
        )
        y &= kind[:, None] == z
        if not c.any():
            continue
        ratio = np.exp(logs[:, j])
        target = ratio - (c < 3)
        values = np.array([u[2] if u else 0 for u in emitted])
        y &= (
            np.abs(target[:, None] - values) * lengths[:, j, None] <= 3 * ratio[:, None]
        )
    return y


def weights(k, q):
    """Equivalent to fitting all response columns with a free intercept."""
    a = k.copy(order="F")
    a.flat[:: len(k) + 1] += 1.0
    fact = cho_factor(a, overwrite_a=True)
    basis = cho_solve(fact, np.column_stack((np.ones(len(k)), q.T)))
    one = basis[:, 0]
    w = basis[:, 1:].T
    w += ((1 - w.sum(1)) / one.sum())[:, None] * one
    if not np.allclose(w.sum(1), 1, rtol=0, atol=1e-8):
        raise ValueError("Intercept drift")
    return w


def context(active, h):
    """Cosines after deleting the conditioning column, including empty rows."""
    pairs = [(i, j) for i, row in enumerate(active) for j in row if j != h]
    if not pairs:
        return csr_matrix((len(active), 1), dtype=float)
    a, b = map(np.asarray, zip(*pairs, strict=True))
    v = 1 / np.sqrt(np.bincount(a)[a])
    return csr_matrix((v, (a, b)), shape=(len(active), int(b.max()) + 1))


def combine(a, b):
    return (a + b + a * b) / 3.0


def select(bank, records, active, h, train, query, shift):
    """Rows of active contain training options followed by generated options."""
    choices = candidates(bank, records)
    n = len(train)
    k = len(query)
    if len(choices) == 1:
        return {a: [choices[0]] * k for a in ARMS[1:]}
    y = response(choices, records)
    f = context(active, h)
    plan = (f[:n] @ f[:n].T).toarray()
    qp = (f[n:] @ f[:n].T).toarray()
    image = train @ train.T
    qi = query @ train.T
    joint = combine(plan, image)
    w = weights(joint, np.vstack((combine(qp, qi), combine(qp, shift @ train.T))))
    estimates = {
        "frequency": np.broadcast_to(y.mean(0), (k, len(choices))),
        "plan": weights(plan, qp) @ y,
        "image": weights(image, qi) @ y,
        "joint": w[:k] @ y,
        "shift": w[k:] @ y,
    }
    out = {}
    for name, v in estimates.items():
        if not np.isfinite(v).all():
            raise ValueError("Nonfinite score")
        out[name] = [
            choices[j] for j in (v >= v.max(1, keepdims=True) - 1e-9).argmax(1)
        ]
    return out


def positions(plan, decoder, obj):
    selected = {
        k: v[j]
        for k, v, j in zip(decoder.keys, decoder.vocab, plan["picks"], strict=True)
        if j
    }
    tags = named_keys(
        {k: v for k, v in selected.items() if len(k) == 1},
        {k: v for k, v in selected.items() if len(k) == 2},
        obj["stitches"],
    )
    return [
        next(i for i, (x, y, _) in enumerate(group) if (a, b) == (x, y))
        for _, _, group, a, b in tags
    ]


@torch.no_grad()
def run(features, data, serial, plain, paired, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in FILES}
    fit = root / "typed_fit/all/done.json"
    _, x, cfg = backbone(features, data, serial, plain, "train")
    _, q, cfg2 = backbone(features, data, serial, plain, "val")
    m = src["typed_draw"][0]
    if not (
        cfg == cfg2
        and len(x) == 10000
        and len(q) == 500
        and hashes["typed_transfer"] == TYPED
        and hashes["draw"] == DRAW
        and m["fit"] == digest(fit)
        and m["paired"] == cfg["paired"]
        and src["typed_transfer"][0]["sources"]["typed_draw"] == hashes["typed_draw"]
    ):
        raise ValueError("Wrong archives")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": hashes,
        "plan": digest(PROTOCOL),
        "data": digest(data / "protocol.json"),
        "plain": digest(plain / "done.json"),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    *FILES.values(),
                    "bundle_neighbors",
                    "program_capacity",
                    "partner_flags",
                    "train_amount_selector",
                    "train_pair_readout",
                    "read_bundle_roles",
                    "draw_typed_construction",
                    "redraw_drafts",
                    "decode_boundary_bundles",
                )
            ),
        },
    }
    model = read(fit)
    decoder, lookup = collect(data, paired, cfg, model)
    x = normalized(x.double()).numpy()
    q = normalized(q.double()).numpy()
    train = [set() for _ in x]
    for h, (ids, _) in lookup.items():
        for idx in ids:
            train[idx].add(h)
    tasks = defaultdict(list)
    contexts = {}
    drawings = {}
    rows = {}
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        t, p, d = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            t["input"] == d["input"]
            and p["input"]["typed_draw"] == sig["typed_draw"]
            and p["input"]["draw"] == sig["draw"]
        ):
            raise ValueError("Different image")
        obj = d["drawings"][d["owners"]["joint"]]["free"]["drawing"]["geometry"]
        drawings[i] = obj
        plan = t["plans"]["joint"]
        ranks = positions(plan, decoder, obj)
        groups = labels(decoder, plan, model["bank"], obj["stitches"])
        contexts[i] = {h for h, _, _ in groups}
        old = p["rules"]["typed"]
        rows[i] = {
            "rank": i,
            "input": sig,
            "rules": {a: old if a == "typed" else [None] * len(old) for a in ARMS},
        }
        for h, ix, opts in groups:
            if opts.count([old[j] for j in ix]) != 1:
                raise ValueError("Unidentified Typed")
            tasks[h].append((i, [(j, ranks[j]) for j in ix]))
    print("options", len(tasks), flush=True)
    for index, (h, probes) in enumerate(sorted(tasks.items()), 1):
        ids, records = lookup[h]
        ix = np.array([i - 1 for i, _ in probes])
        active = [train[i] for i in ids] + [contexts[i] for i, _ in probes]
        predictions = select(
            model["bank"][h], records, active, h, x[ids], q[ix], q[(ix + 1) % 500]
        )
        for arm, block in predictions.items():
            for (i, addresses), vec in zip(probes, block, strict=True):
                dest = rows[i]["rules"][arm]
                for j, pos in addresses:
                    if dest[j] is not None:
                        raise ValueError("Duplicate")
                    dest[j] = vec[pos]
        if index % 100 == 0:
            print("options done", index, flush=True)
    for i, r in rows.items():
        for v in r["rules"].values():
            if None in v:
                raise ValueError("Missing request")
            expand(drawings[i], v)
    seal(root / "context_kernel", stamp, list(rows.values()), first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
