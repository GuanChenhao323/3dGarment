"""Measure image-only proposal coverage before running any reference checks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import LIMIT
from compare_layout import verify
from diagnose_slots import pair_graph, truth
from predict_layout import restore
from predict_slots import models, pairings
from predict_stitch_program import digest, read, record_json
from score_slots import inputs
from summarize_visual_mates import write
from train_layout import boundaries


@torch.no_grad()
def beam(model, x, k=8):
    z = model.encoder(x)
    cp = model.count(z).log_softmax(1)
    ids = cp.argsort(dim=1, descending=True, stable=True)[:, :k]
    n = ids.flatten() + 1
    cost = cp.gather(1, ids).reshape(-1, 1)
    batch = len(n)
    z = z.repeat_interleave(k, 0)
    m = torch.zeros(batch, 1, 1, dtype=torch.long)
    state = None
    for i in range(int(n.max())):
        w = cost.shape[1]
        logits, h = model.step(
            z.repeat_interleave(w, 0),
            n.repeat_interleave(w),
            m[:, :, -1].reshape(-1, 1),
            i,
            state,
        )
        logp = logits[:, 0].log_softmax(1).reshape(batch, w, -1)
        options = logp.size(2)
        values = (cost[:, :, None] + logp).flatten(1)
        order = values.argsort(dim=1, descending=True, stable=True)[:, :k]
        if w == k:
            order = torch.where(n[:, None] > i, order, torch.arange(k)[None] * options)
        parent = order // options
        scores = values.gather(1, order)
        cost = scores if w == 1 else torch.where(n[:, None] > i, scores, cost)
        m = torch.cat(
            (
                m.gather(1, parent[:, :, None].expand(-1, -1, i + 1)),
                (order % options + 3)[:, :, None],
            ),
            2,
        )
        state = h[:, (parent + torch.arange(batch)[:, None] * w).flatten()].contiguous()
    if not torch.isfinite(cost).all():
        raise ValueError("Bad scores")
    rows = []
    for j in range(0, batch, k):
        rows.append(
            [
                [m[r, c, 1 : 1 + int(n[r])].tolist(), float(cost[r, c])]
                for r in range(j, j + k)
                for c in range(k)
            ]
        )
    return rows


def pools(roll, search):
    if (
        len(search) != 64
        or len({tuple(t) for t, v in search}) != 64
        or len({len(t) for t, v in search}) != 8
        or len(search[0][0]) != len(roll)
    ):
        raise ValueError("Bad proposal set")
    v = [x for x, _ in search]
    return {
        "greedy": [roll],
        "joint_mode": [max(search, key=lambda p: p[1])[0]],
        "top_count": v[:8],
        "multi_count": v,
    }


def measure(pool, target, novel, recoverable):
    ok = [v for v in pool if sum(v) + len(v) <= LIMIT]
    hit = int(target in ok)
    return {
        "candidates": len(pool),
        "within_limit": len(ok),
        "count": int(any(len(p) == len(target) for p in ok)),
        "ordered": hit,
        "unordered": int(any(sorted(p) == sorted(target) for p in ok)),
        "novel_target": int(novel),
        "ordered_novel": hit * int(novel),
        "recoverable": int(recoverable),
        "covered_recoverable": hit * int(recoverable),
    }


@torch.no_grad()
def run(features, data, fit, plan, baseline, pred, paired, refs, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    nets, x, proofs = models(features, data, fit)
    net = restore(features, fit, plan, x)
    verify(pred, baseline)
    cfg = read(pred / "protocol.json")
    if cfg["training"] != proofs or cfg["plan"] != digest(plan / "done.json"):
        raise ValueError("Mismatched models")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "pred": digest(pred / "done.json"),
            "baseline": digest(baseline / "done.json"),
            "helpers": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "train_layout",
                    "predict_layout",
                    "compare_layout",
                    "score_slots",
                    "diagnose_slots",
                    "stitch_topology",
                )
            },
        },
    )
    files = {}
    for j in range(0, len(x), 16):
        for i, search in enumerate(beam(net, x[j : j + 16]), j + 1):
            name = f"case_{i:03d}.json"
            v = read(pred / "program" / name)["draw"]["sizes"]
            pools(v, search)
            record_json(out / name, {"rank": i, "roll": v, "search": search})
            files[name] = digest(out / name)
    if len(files) != len(x):
        raise ValueError("Missing image")
    record_json(
        out / "done.json", {"files": files, "source": digest(out / "protocol.json")}
    )
    print("sealed", len(files), flush=True)
    cases, _, unseen = inputs(paired, refs, baseline)
    if (
        digest(data / "shapes.npz")
        != read(data / "protocol.json")["files"]["shapes.npz"]
    ):
        raise ValueError("Changed training shapes")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        library = {
            tuple(t[t > 0].tolist()) for t in boundaries(f["steps"], f["offsets"])
        }
    rows = []
    model = nets["program"]
    for i, c in enumerate(cases[:8] if first else cases, 1):
        saved = read(out / f"case_{i:03d}.json")
        target, p = truth(json.loads(c["geometry_text"]))
        pairs, flips, _, _ = pairings(
            model, model.encoder(x[i - 1 : i]), "program", target
        )
        q = [[*ab, f] for ab, f in zip(pairs, flips, strict=True)]
        recoverable = bool(q) and pair_graph(target, q) == pair_graph(target, p)
        scores = {
            k: measure(v, target, tuple(target) not in library, recoverable)
            for k, v in pools(saved["roll"], saved["search"]).items()
        }
        rows.append((unseen[i - 1], scores))
    summary = []
    for support in ("total", "seen", "unseen"):
        group = [
            r
            for label, r in rows
            if support == "total" or label == int(support == "unseen")
        ]
        if not group:
            continue
        for a in group[0]:
            summary.append(
                dict(
                    support=support,
                    n=len(group),
                    mode=a,
                    **{k: sum(r[a][k] for r in group) for k in group[0][a]},
                )
            )
    write(out / ("first.csv" if first else "summary.csv"), summary)
    print("complete", len(rows), len(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "fit",
        "plan",
        "baseline",
        "pred",
        "paired",
        "refs",
        "out",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
