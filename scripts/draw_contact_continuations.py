"""Run frozen closure and seam projections on image-generated development structures."""

import argparse
import json
from pathlib import Path

import torch
from beam_prefix import choices
from continue_contact_images import select
from direct_gather_mode import finish
from draw_external_fronts import draw
from draw_port_stream import checked
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load as vectors
from train_signed_feed import load

from sewable.gen.stitch_program import compact

SOURCES = ("beam", "nearest", "image")
MODES = ("post", "fixed", "equal", "separate")
SIZE = 112


def candidates(row):
    beam = row["baseline"]
    j = choices(beam)["mean"]
    result = {"beam": beam[j]["actions"] if j is not None else None}
    paths = {int(k): v for k, v in row["paths"].items()}
    for m in SOURCES[1:]:
        ids = select(paths, row["menu"][m])
        if ids != row["selected"][m]:
            raise ValueError("Changed selection")
        result[m] = None if ids["mean"] is None else paths[ids["mean"]]["actions"]
    return result


def render(ctx, i, image, t):
    if t is None:
        return {"status": "empty"}
    return draw(ctx, i, image, [{"actions": t, "logp": 0.0}])


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    weights,
    model,
    base,
    prev,
    full,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = vectors(weights, cfg, plain, relations, fit)
    learned = load(model, cfg, plain, relations)
    ctx = (
        net,
        heads(relations, plain, cfg),
        recv["independent"],
        vec,
        {"separate": learned["separate"]},
    )
    info = read(full / "protocol.json")
    src = read(full / "all/done.json")
    if (
        short
        or small
        or cfg["pilot"]
        or not out.resolve().is_relative_to(Path.home().resolve())
        or info["paired"] != cfg["paired"]
        or src["source"] != digest(full / "protocol.json")
        or info["helpers"] != signature(info["helpers"])
        or info["code"]
        != digest(Path(__file__).with_name("continue_contact_images.py"))
    ):
        raise ValueError("Different generator")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "paired": cfg["paired"],
            "full": digest(full / "all/done.json"),
            "helpers": signature(
                (
                    "continue_contact_images",
                    "draw_external_fronts",
                    "draw_panel_vectors",
                    "draw_signed_feed",
                    "predict_receiver",
                    "train_pair_readout",
                    "predict_pair_readout",
                    "train_signed_feed",
                    "train_panel_vectors",
                    "draw_prefix_beam",
                    "draw_port_stream",
                    "beam_prefix",
                )
            ),
            "checks": [digest(d / "all/done.json") for d in (base, prev)],
            "models": [
                digest(d / "done.json") for d in (plain, relations, fit, weights, model)
            ],
        },
    )
    stamp = digest(out / "protocol.json")
    if first:
        before, old = [read(d / "all/done.json")["files"] for d in (base, prev)]
        for i in range(1, 9):
            block = checked(base, before, i)["plain"]
            p = choices(block["beam"])["mean"]
            t = block["beam"][p]["actions"] if p is not None else None
            e = render(ctx, i, x[i - 1 : i], t)
            orig = checked(prev, old, i)["paths"]["plain"]
            expected = orig["entries"][orig["owners"]["separate"]]
            if e["status"] == "ok":
                v = {
                    "drawing": e["drafts"]["separate"],
                    "rules": e["rules"],
                    "solution": e["steps"]["separate"],
                }
                if json.loads(compact(v)) != expected:
                    raise ValueError("Changed closure")
            elif expected["drawing"]["status"] == "ok":
                raise ValueError("Lost drawing")
        print("replayed", 8, flush=True)
    else:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Changed pilot")
    saved = {}
    for i in range(1, 1 + (8 if first else SIZE)):
        name = f"internal_{i:03d}.json"
        f = full / name
        r = read(f)
        if (
            digest(f) != src["files"][name]
            or r["input"] != "internal"
            or r["rank"] != i
            or r["source"] != src["source"]
        ):
            raise ValueError("Wrong input")
        dest = out / f"case_{i:03d}.json"
        if not first and i <= 8:
            checked(out, pilot["files"], i)
        else:
            acts = candidates(r)
            entries = {}
            owners = {}
            cache = {}
            for m, t in acts.items():
                owner = cache.setdefault(bytes(t or []), m)
                owners[m] = owner
                if owner == m:
                    entries[m] = render(ctx, i, x[i - 1 : i], t)
            record_json(
                dest,
                json.loads(
                    compact(
                        {
                            "rank": i,
                            "source": stamp,
                            "input": digest(f),
                            "owners": owners,
                            "entries": entries,
                        }
                    )
                ),
            )
        saved[dest.name] = digest(dest)
        if i % 8 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", saved)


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
        "model",
        "base",
        "prev",
        "full",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
