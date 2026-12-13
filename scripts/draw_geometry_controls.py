"""Rule-free and geometry-only controls on the same unclosed predicted vectors."""

import argparse
import json
import math
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_live_address import selected
from draw_panel_vectors import proposals
from draw_port_stream import checked
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load

from sewable.gen.stitch_program import compact


def measured(pair):
    a, b = pair
    if not all(math.isfinite(v) and v >= 0 for v in pair):
        raise ValueError("Bad unclosed lengths")
    r = max(a, b) / max(min(a, b), 0.1)
    if abs(a - b) <= 1 or r < 1.1:
        return 0
    return ["gather", int(b > a), min(r, 3.0)]


def generate(ctx, i, seq, b):
    net, x, cls, vec = ctx
    draft = b["drafts"]["free"]
    d = draft["drawing"]
    if d["status"] != "ok":
        if b["drafts"]["late"]["drawing"]["status"] == "ok":
            raise ValueError("Inconsistent original")
        return {
            "owners": {"equal": "equal", "threshold": "equal"},
            "entries": {
                "equal": {
                    "drawing": d,
                    "rules": [],
                    "solution": solve(d, {})["independent"],
                }
            },
        }
    before = draft["before"]
    raw = [measured(t) for t in before]
    owners = {}
    entries = {}
    for m, codes in (("equal", [0] * len(raw)), ("threshold", raw)):
        if m == "threshold" and not any(codes):
            owners[m] = "equal"
            continue
        owners[m] = m
        if codes == b["rules"]:
            z = b["drafts"]["late"]
            ev = b["solutions"]["late"]["independent"]
        else:
            a = proposals(net, x[i - 1 : i], seq, vec, cls, d, codes)
            if a["free"] != draft:
                raise ValueError("Changed vector proposal")
            z = a["late"]
            ev = solve(z["drawing"], {"independent": codes})["independent"]
        if z["before"] != before or z["vectors"] != draft["vectors"]:
            raise ValueError("Changed chords")
        entries[m] = {"drawing": z["drawing"], "solution": ev, "rules": codes}
    return {"owners": owners, "entries": entries}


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
        result = generate(ctx, i, selected(p["plain"]), b)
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
