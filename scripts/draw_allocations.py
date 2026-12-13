"""Choose donor and receiver lengths using shared unclosed image predictions."""

import argparse
import json
from pathlib import Path

import torch
from allocate_material import ARMS, choose
from anonymous_pattern import FREE
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_closed_lengths import factors
from draw_live_address import selected
from draw_port_stream import checked
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from predict_stitch_vertex import redraw
from seam_fragments import signature
from train_closed_lengths import project
from train_pair_readout import backbone, encode
from train_panel_vectors import construct, load, sizes, topology
from train_stitch_vertex import links

from sewable.gen.stitch_program import compact


def generate(ctx, i, seq, b, h):
    net, x, _, _ = ctx
    draft = b["drafts"]["free"]
    d = draft["drawing"]
    block = h["paths"]["plain"]
    old = block["entries"][block["owners"]["separate"]]
    codes = old["rules"]
    owners = dict.fromkeys(ARMS, "orthogonal")
    if d["status"] != "ok" or not any(codes):
        return {"owners": owners, "entries": {}, "active": 0}
    _, k, v = encode(net, x[i - 1 : i], trajectory(seq)[None], torch.tensor([len(seq)]))
    mask = torch.tensor(seq) >= FREE
    idx, nxt, *_ = links(seq)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack((a, nxt[a]), 1)]
    kind = k[0].argmax(1)
    controls = 60 * v[0, a, 2:6].sinh()
    base = torch.tensor(draft["start"])
    vec = torch.tensor(draft["vectors"])
    top = topology(sizes(seq), edges, len(base))
    ratio = factors(codes)
    before = torch.tensor(draft["before"])
    center = project(before, ratio)

    def xy(goal):
        return construct(
            vec,
            base,
            edges,
            kind[a],
            controls,
            torch.as_tensor(goal, dtype=vec.dtype),
            top,
        )

    def position(goal):
        return xy(goal).double().numpy()

    def drawing(goal):
        return redraw(
            d["geometry"], seq, kind.tolist(), v[0], mask, (xy(goal) / 120).asinh()
        )

    if drawing(before) != d or drawing(center) != old["drawing"]:
        raise ValueError("Free and orthogonal closures must replay exactly")
    plans = choose(
        before.double().numpy(),
        ratio.double().numpy(),
        center.double().numpy(),
        position,
        position(before),
    )
    entries = {}
    cache = {compact(old["drawing"]): "orthogonal"}
    for m, z in plans.items():
        draw = drawing(z)
        key = compact(draw)
        if key not in cache:
            entries[m] = {
                "drawing": draw,
                "rules": codes,
                "solution": solve(draw, {"independent": codes})["independent"],
            }
            cache[key] = m
        owners[m] = cache[key]
    return {
        "owners": owners,
        "entries": entries,
        "active": sum(bool(c) for c in codes),
        "goals": {k: t.tolist() for k, t in plans.items()},
    }


@torch.no_grad()
def run(
    features, data, serial, plain, relations, fit, weights, pred, vec, link, out, first
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    model, small = load(weights, cfg, plain, relations, fit)
    ctx = net, x, heads(relations, plain, cfg), model
    args = [
        (pred, "predict_completed_pairs"),
        (vec, "draw_panel_vectors"),
        (link, "draw_signed_feed"),
    ]
    (pm, pf), (vm, vf), (lm, lf) = [inputs(d, "all", k) for d, k in args]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or small
        or vm["fit"] != digest(weights / "done.json")
        or cfg["paired"] != pm["paired"]
        or vm["paired"] != pm["paired"]
        or lm["pred"] != digest(pred / "all/done.json")
        or lm["base"] != digest(vec / "all/done.json")
    ):
        raise ValueError("Wrong model or generated paths")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **lm["helpers"],
                **signature(
                    tuple(k for _, k in args)
                    + (
                        "draw_live_address",
                        "allocate_material",
                        "train_closed_lengths",
                        "predict_stitch_vertex",
                        "predict_receiver",
                        "train_panel_vectors",
                        "predict_pair_readout",
                    )
                ),
            },
            "archives": [digest(d / "all/done.json") for d, _ in args],
            "paired": cfg["paired"],
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        p, b, h = [
            checked(d, dd, i) for (d, _), dd in zip(args, (pf, vf, lf), strict=True)
        ]
        if h["input"] != pf[f] or h["base"] != vf[f] or b["path"] != p["input"]:
            raise ValueError("Input mismatch")
        result = generate(ctx, i, selected(p["plain"]), b, h)
        record_json(
            out / f,
            json.loads(
                compact(
                    {
                        "rank": i,
                        "source": stamp,
                        "input": [pf[f], vf[f], lf[f]],
                        **result,
                    }
                )
            ),
        )
        files[f] = digest(out / f)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "weights",
        "pred",
        "vec",
        "link",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
