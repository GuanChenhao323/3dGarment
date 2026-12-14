"""Select discrete amount windows from the frozen image head without reference access."""

import argparse
import math
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_amount_quantiles import menus
from draw_amount_text import directed
from draw_port_stream import checked
from intervene_contact_amount import pattern
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_pair_readout import backbone
from train_signed_feed import HIGH, LOW, K, load

DELTA = (HIGH - LOW) / (K - 1)


def centers(law, radius, budget):
    """Maximize mass covered by equal-width windows, returning sorted bin indices."""
    n = len(law)
    if (
        not n
        or radius < 0
        or budget < 1
        or not all(math.isfinite(x) and x >= 0 for x in law)
    ):
        raise ValueError("Invalid law or budget")
    w = 2 * radius + 1
    if w >= n:
        return [n // 2]
    if w * budget >= n:
        return sorted({min(j + radius, n - 1 - radius) for j in range(0, n, w)})
    # For total width below n, shift overlapping intervals apart until disjoint.
    # Each step can preserve the original union. Then optimize disjoint blocks.
    mass = [math.fsum(law[j : j + w]) for j in range(n - w + 1)]
    prev = [(0.0, ())] * (n + 1)
    for k in range(1, budget + 1):
        dp = [(-math.inf, ())] * (n + 1)
        for j in range(k * w, n + 1):
            v, idx = prev[j - w]
            take = (v + mass[j - w], idx + (j - w + radius,))
            dp[j] = take if take[0] > dp[j - 1][0] else dp[j - 1]
        prev = dp
    return list(prev[-1][1])


def proposals(law, length):
    if length <= 0 or not math.isfinite(length) or abs(sum(law) - 1) > 1e-8:
        raise ValueError("Invalid proposal scale")
    radius = math.floor(3 / (length * DELTA))
    result = {}
    for size in (1, 5):
        ids = centers(law, radius, size)
        result[str(size)] = [min(3.0, max(1.1, 1 / (1 - LOW - i * DELTA))) for i in ids]
    return result


def propose(ctx, d, u):
    e = d["entry"]
    if e["status"] != "ok":
        return []
    net, x, cls, reader = ctx
    i = d["rank"]
    t = d["beam"][d["pick"]]["actions"]
    out = reader(directed(net, x[i - 1 : i], t, cls))
    if menus(out, e["rules"]["learned"], i) != u["rules"]:
        raise ValueError("Different quantiles")
    law = out[1].double().softmax(2)
    f = e["drafts"]["free"]
    p = pattern(f)
    result = []
    for j, (c, st) in enumerate(
        zip(u["rules"]["learned"], f["geometry"]["stitches"], strict=True)
    ):
        if not c:
            result.append(None)
            continue
        length = p.edge(tuple(st[c[1]])).length()
        result.append(
            {
                "side": c[1],
                "length": length,
                "windows": proposals(law[j, c[1]].tolist(), length),
            }
        )
    return result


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
                    "draw_amount_quantiles",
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
                out / name,
                {
                    "rank": i,
                    "source": stamp,
                    "inputs": inputs,
                    "proposals": propose(ctx, d, u),
                },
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
