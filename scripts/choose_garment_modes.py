"""Rank four solved alternatives by predicted probability of satisfying an unseen instruction."""

import argparse
import math
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_amount_text import directed
from draw_garment_modes import BASE, components
from draw_port_stream import checked
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from intervene_contact_amount import pattern
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_pair_readout import backbone
from train_signed_feed import HIGH, LOW, K, decode, load

METHODS = ("log", "sum", "role")
NAMES = components("shared")


def probability(role, law, edge):
    a, b = edge.unbind(1)
    u = 1 - torch.linspace(LOW, HIGH, K, dtype=torch.double)
    equal = (a - b).abs() <= 3
    mask = (edge[:, :, None] * u - edge.flip(1)[:, :, None]).abs() <= 3
    p = role[:, 0] * equal + (role[:, 1:] * (mask * law).sum(2)).sum(1)
    if not torch.isfinite(p).all() or p.min() < 0 or p.max() > 1 + 1e-8:
        raise ValueError("Invalid probability")
    return p


def select(prior, stats):
    valid = [j for j, v in enumerate(stats) if v]
    clean = [j for j in valid if not stats[j]["cut"]]

    def pick(k):
        if not valid:
            return max(range(len(prior)), key=prior.__getitem__)
        return max(clean or valid, key=lambda i: (stats[i][k], prior[i]))

    return {m: pick(m) for m in METHODS}


def solution(e, u, name):
    owner = u["owners"][name]
    if owner in BASE:
        key = e["owners"][owner]
        return e["drafts"][key], e["steps"][key]
    rec = u["entries"][owner]
    return rec["draft"], rec["step"]


def rank(ctx, d, u):
    net, x, cls, reader = ctx
    e = d["entry"]
    if e["status"] != "ok":
        return {"picks": {}, "stats": []}
    i = d["rank"]
    t = d["beam"][d["pick"]]["actions"]
    out = reader(directed(net, x[i - 1 : i], t, cls))
    if decode(out)[0] != e["rules"]["learned"]:
        raise ValueError("Old posterior changed")
    r, b = [v.double().softmax(-1) for v in out]
    z = u["pred"]["shared"]
    stats = []
    for name, codes in zip(NAMES, z["components"], strict=True):
        draft, step = solution(e, u, name)
        if step["status"] != "ok":
            stats.append({})
            continue
        q = restore(pattern(draft), **step["step"])
        stitches = draft["geometry"]["stitches"]
        if len(stitches) != len(r) or stitches != e["raw"]["geometry"]["stitches"]:
            raise ValueError("Wrong addresses")
        edge = torch.tensor(
            [[q.edge(tuple(v)).length() for v in st[:2]] for st in stitches],
            dtype=torch.double,
        ).reshape(-1, 2)
        p = probability(r, b, edge) if len(edge) else torch.empty(0)
        agreement = sum(
            math.log(max(1e-9, float(r[j, c[1] + 1 if c else 0])))
            for j, c in enumerate(codes)
        )
        stats.append(
            {
                "cut": int(bool(failures(q))),
                "log": float(p.clamp_min(1e-9).log().sum()),
                "sum": float(p.sum()),
                "role": agreement,
            }
        )
    return {"picks": select(z["prior"], stats), "stats": stats}


@torch.no_grad()
def run(features, data, serial, plain, relations, model, draw, pred, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    reader = load(model, cfg, plain, relations)["separate"]
    ctx = net, x, heads(relations, plain, cfg), reader
    roots = draw, pred
    meta = [read(v / "protocol.json") for v in roots]
    src = [read(v / "all/done.json") for v in roots]
    hashes = [digest(v / "all/done.json") for v in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or cfg["pilot"]
        or meta[0]["paired"] != cfg["paired"]
        or meta[0]["weights"][4] != digest(model / "done.json")
        or meta[1]["source"] != hashes[0]
    ):
        raise ValueError("Wrong cohort")
    for root, m, s in zip(roots, meta, src, strict=True):
        if m["helpers"] != signature(m["helpers"]) or s["source"] != digest(
            root / "protocol.json"
        ):
            raise ValueError("Changed archive")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes,
            "helpers": signature(
                (
                    "draw_garment_modes",
                    "draw_amount_text",
                    "train_signed_feed",
                    "train_pair_readout",
                    "intervene_contact_amount",
                    "guard_cut_geometry",
                    "free_boundary_lengths",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot drift")
    files = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        d, u = [checked(v, s["files"], i) for v, s in zip(roots, src, strict=True)]
        inputs = [s["files"][name] for s in src]
        if u["input"] != inputs[0]:
            raise ValueError("Different drawing")
        if not first and i <= 120:
            if checked(out, pilot["files"], i)["inputs"] != inputs:
                raise ValueError("Pilot changed")
        else:
            record_json(
                out / name, dict(rank=i, source=stamp, inputs=inputs, **rank(ctx, d, u))
            )
        files[name] = digest(out / name)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "model",
        "draw",
        "pred",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
