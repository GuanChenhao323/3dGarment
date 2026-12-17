"""First decide the family and donor of each join, then choose the amounts."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from bundle_neighbors import FILES, code, collect
from compare_vertex_transfer import inputs
from context_kernel import candidates, combine, context, positions, response, weights
from draw_port_stream import checked
from grade_context_kernel import PRED
from marginal_draw import seal
from partner_flags import normalized
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from program_capacity import labels
from seam_fragments import signature
from train_pair_readout import backbone

from sewable.gen.stitch_program import expand

BASE = ("typed", "frequency", "joint", "shift")
NEW = ("prior", "priority", "rotated", "locked")
PROTOCOL = Path("docs/context-priority.md")


def family(v):
    return tuple(0 if u == 0 else (1 if u[0] == "ease" else 3) + u[1] for u in v)


def argmax(x):
    if not np.isfinite(x).all():
        raise ValueError("Invalid score")
    return (x >= x.max(1, keepdims=True) - 1e-9).argmax(1)


def decide(choices, records, y, w, locked):
    tags = list(dict.fromkeys(map(family, choices)))
    idx = {tag: i for i, tag in enumerate(tags)}
    lookup = np.array([idx[family(v)] for v in choices])
    correct = np.array(
        [
            idx[family([code(c, r) for c, r in zip(t, s, strict=True)])]
            for t, s, _ in records
        ]
    )
    signatures = correct[:, None] == np.arange(len(tags))
    if not signatures.any(0).all():
        raise ValueError("Empty signature")
    scores = w @ y
    winning = argmax(w @ signatures)
    out = [argmax(scores)]
    for key in (winning, locked):
        if key is None:
            continue
        label = key if key is winning else np.array([idx[family(v)] for v in key])
        low = scores.min(1, keepdims=True) - 1
        out.append(argmax(np.where(label[:, None] == lookup, scores, low)))
    return [[choices[j] for j in row] for row in out]


def choose(bank, records, active, h, train, query, shift, locks):
    choices = candidates(bank, records)
    n, k = len(train), len(query)
    if len(choices) == 1:
        return {a: [choices[0]] * k for a in (*BASE[1:], *NEW)}
    y = response(choices, records)
    f = context(active, h)
    plan = (f[:n] @ f[:n].T).toarray()
    qp = (f[n:] @ f[:n].T).toarray()
    w = weights(
        combine(plan, train @ train.T),
        np.vstack((combine(qp, query @ train.T), combine(qp, shift @ train.T))),
    )
    freq, prior = decide(choices, records, y, np.full((1, n), 1 / n), None)
    joint, priority, locked = decide(choices, records, y, w[:k], locks)
    shifted, rotated = decide(choices, records, y, w[k:], None)
    return {
        "frequency": freq * k,
        "prior": prior * k,
        "joint": joint,
        "shift": shifted,
        "priority": priority,
        "rotated": rotated,
        "locked": locked,
    }


@torch.no_grad()
def run(features, data, serial, plain, paired, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    old, of = inputs(root / "context_kernel", "all", "context_kernel")
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in FILES}
    fit = root / "typed_fit/all/done.json"
    _, x, cfg = backbone(features, data, serial, plain, "train")
    _, q, cfg2 = backbone(features, data, serial, plain, "val")
    if not (
        cfg == cfg2
        and len(x) == 10000
        and len(q) == 500
        and old["sources"] == hashes
        and digest(root / "context_kernel/all/done.json") == PRED
        and src["typed_draw"][0]["fit"] == digest(fit)
        and old["plain"] == digest(plain / "done.json")
        and old["data"] == digest(data / "protocol.json")
    ):
        raise ValueError("Wrong archives")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": {**hashes, "context_kernel": PRED},
        "plan": digest(PROTOCOL),
        "helpers": {
            **old["helpers"],
            **signature(("context_kernel", "grade_context_kernel")),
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
    prior = {}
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
        before = checked(root / "context_kernel", of, i)
        if before["input"] != sig or before["rules"]["typed"] != old:
            raise ValueError("Changed input")
        prior[i] = before["rules"]
        sig["context_kernel"] = of[f"case_{i:03d}.json"]
        rows[i] = {
            "rank": i,
            "input": sig,
            "rules": {
                a: old if a == "typed" else [None] * len(old) for a in (*BASE, *NEW)
            },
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
        locks = [
            [prior[i]["typed"][j] for j, _ in sorted(links, key=lambda t: t[1])]
            for i, links in probes
        ]
        predictions = choose(
            model["bank"][h],
            records,
            active,
            h,
            x[ids],
            q[ix],
            q[(ix + 1) % 500],
            locks,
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
        if any(r["rules"][a] != prior[i][a] for a in BASE) or family(
            r["rules"]["locked"]
        ) != family(prior[i]["typed"]):
            raise ValueError("Controls changed")
        for v in r["rules"].values():
            if None in v:
                raise ValueError("Missing request")
            expand(drawings[i], v)
    seal(root / "context_priority", stamp, list(rows.values()), first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
