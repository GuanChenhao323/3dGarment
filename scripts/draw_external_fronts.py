"""Blind transfer of frozen image weights. Only front PNG files are opened in the external tree."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from beam_anonymous import search
from beam_prefix import choices
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from draw_signed_feed import readouts
from mate_image_features import describe
from PIL import Image
from predict_pair_readout import heads
from predict_part_aux import restore
from predict_receiver import load as receivers
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load as vectors
from train_signed_feed import load

from sewable.gen.stitch_program import compact

FAMILIES = (
    "dress",
    "jacket_hood_sleeveless",
    "jacket_sleeveless",
    "jumpsuit",
    "skirt_waistband",
    "tee_hood",
    "wb_jumpsuit_sleeveless",
)
SAMPLE = 16
ROOT = Path("/home/nvme04/datasets/garment/neuraltailor-data/test")
N = len(FAMILIES)
METHODS = ("raw", "post", "fixed", "equal", "separate")


def order(names):
    return sorted(names, key=lambda s: hashlib.sha256(s.encode()).hexdigest())


def roster():
    lists = []
    for family in FAMILIES:
        root = ROOT / (family + "_150")
        names = order(p.name for p in root.iterdir() if p.is_dir())
        if len(names) != 150:
            raise ValueError("External population changed")
        lists.append(names[:SAMPLE])
    return [
        {"family": family, "name": names[j], "slot": j}
        for j in range(SAMPLE)
        for family, names in zip(FAMILIES, lists, strict=True)
    ]


def folder(case):
    return ROOT / (case["family"] + "_150") / case["name"]


def foreground_descriptor(raw):
    """Fit smooth lighting per image without seeing any other example or label."""
    with Image.open(io.BytesIO(raw)) as p:
        rgb = Image.alpha_composite(
            Image.new("RGBA", p.size, "white"), p.convert("RGBA")
        ).convert("RGB")
        pixels = np.asarray(
            rgb.resize((192, 192), Image.Resampling.BOX), dtype=float
        ).reshape(-1, 3)
    x, y = np.mgrid[-1:1:192j, -1:1:192j]
    basis = np.stack(
        [(x**i * y**j).ravel() for i in range(4) for j in range(4 - i)], axis=1
    )
    mask = np.ones(len(pixels), bool)
    for _ in range(6):
        fit = basis @ np.linalg.lstsq(basis[mask], pixels[mask], rcond=None)[0]
        delta = np.abs(pixels - fit).max(1)
        mask = delta <= np.quantile(delta, 0.72)
    pixels[delta <= 15] = 255
    with io.BytesIO() as buf:
        Image.fromarray(pixels.reshape(192, 192, 3).astype("uint8")).save(
            buf, format="PNG"
        )
        return describe(buf.getvalue())


def images(cases, state, foreground):
    data = []
    hashes = []
    for c in cases:
        f = folder(c) / (c["name"] + "_camera_front.png")
        if not f.is_file():
            data.append(None)
            hashes.append(None)
            continue
        raw = f.read_bytes()
        hashes.append(hashlib.sha256(raw).hexdigest())
        data.append(foreground_descriptor(raw) if foreground else describe(raw))
    keep = [i for i, r in enumerate(data) if r is not None]
    x = torch.from_numpy(np.stack([data[i] for i in keep]))
    return hashes, keep, ((x - state["mean"]) / state["std"]).clamp(-5, 5)


def draw(ctx, rank, img, beam):
    net, cls, recv, vec, head = ctx
    j = choices(beam)["mean"]
    if j is None:
        return {"status": "empty"}
    t = beam[j]["actions"]
    first = render_choice(net, img, cls, recv, t, rank, 1.1)["drawing"]
    if first["status"] != "ok":
        return {"status": first["status"], "pick": j}
    codes = readouts(net, img, t, cls, head)["separate"][0]
    eq = [0] * len(codes)
    a = proposals(net, img, t, vec, cls, first, eq)
    b = proposals(net, img, t, vec, cls, first, codes)
    if a["free"] != b["free"] or a["late"]["vectors"] != b["late"]["vectors"]:
        raise ValueError("Different raw proposals")
    drafts = {
        k: z["drawing"]
        for k, z in (("free", a["free"]), ("equal", a["late"]), ("separate", b["late"]))
    }
    steps = solve(drafts["free"], {"post": eq, "fixed": codes})
    for k, rules in (("equal", eq), ("separate", codes)):
        steps[k] = solve(drafts[k], {"independent": rules})["independent"]
    return {"status": "ok", "pick": j, "rules": codes, "drafts": drafts, "steps": steps}


def replay(ctx, searcher, x, path, previous):
    info, h = inputs(path, "all", "predict_completed_pairs")
    _, scores = inputs(previous, "all", "draw_signed_feed")
    for i, b in enumerate(search(searcher, x[:8], 8), 1):
        old = checked(path, h, i)["plain"]
        if b != old["beam"] or choices(b) != old["picks"]:
            raise ValueError("Different original image search")
        result = draw(ctx, i, x[i - 1 : i], b)
        ref = checked(previous, scores, i)["paths"]["plain"]
        base = ref["entries"][ref["owners"]["separate"]]
        if result["status"] == "ok":
            curr = {
                "rules": result["rules"],
                "drawing": result["drafts"]["separate"],
                "solution": result["steps"]["separate"],
            }
            if json.loads(compact(curr)) != base:
                raise ValueError("Different original drawings or projections")
        elif base["drawing"]["status"] == "ok":
            raise ValueError("Lost a drawing")
    return info["paired"]


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    prior,
    fit,
    weights,
    model,
    path,
    previous,
    out,
    first,
    foreground=False,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Private output required")
    out.mkdir(exist_ok=True, parents=True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    searcher = restore(prior, cfg, plain, x, False)["plain"]
    receiver, short = receivers(fit, cfg, plain, relations, False)
    vec, small = vectors(weights, cfg, plain, relations, fit)
    learned = load(model, cfg, plain, relations)
    ctx = (
        net,
        heads(relations, plain, cfg),
        receiver["independent"],
        vec,
        {"separate": learned["separate"]},
    )
    if (
        short
        or small
        or cfg["pilot"]
        or replay(ctx, searcher, x, path, previous) != cfg["paired"]
    ):
        raise ValueError("Wrong study")
    print("replayed eight original searches and drawings", flush=True)
    cases = roster()
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "cases": cases,
            "foreground": foreground,
            "paired": cfg["paired"],
            "models": [
                digest(d / "done.json")
                for d in (plain, relations, prior, fit, weights, model)
            ],
            "checks": [digest(r / "all/done.json") for r in (path, previous)],
            "helpers": signature(
                (
                    "beam_anonymous",
                    "beam_prefix",
                    "draw_panel_vectors",
                    "draw_prefix_beam",
                    "draw_signed_feed",
                    "mate_image_features",
                    "predict_pair_readout",
                    "predict_part_aux",
                    "predict_receiver",
                    "train_pair_readout",
                    "train_panel_vectors",
                    "train_signed_feed",
                    "free_pair_readout",
                    "run_free_boundary",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    state = torch.load(plain / "final.pt", map_location="cpu", weights_only=True)
    files = {}
    start = 0
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp or len(pilot["files"]) != N:
            raise ValueError("Missing pilot")
        for i in range(1, N + 1):
            f = f"case_{i:03d}.json"
            checked(out, pilot["files"], i)
            files[f] = pilot["files"][f]
        start = N
    for index in range(start, N if first else N * SAMPLE, N):
        hashes, valid, img = images(cases[index : index + N], state, foreground)
        pred = {}
        for j, beam in enumerate(search(searcher, img, 8)):
            pos = valid[j]
            pred[pos] = {
                "beam": beam,
                **draw(ctx, index + pos + 1, img[j : j + 1], beam),
            }
        for j in range(N):
            i = index + j + 1
            f = f"case_{i:03d}.json"
            row = {
                "rank": i,
                "source": stamp,
                "image": hashes[j],
                **pred.get(j, {"status": "no_image", "beam": []}),
            }
            record_json(out / f, json.loads(compact(row)))
            files[f] = digest(out / f)
        print(index + N, sum(v["status"] == "ok" for v in pred.values()), flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "prior",
        "fit",
        "weights",
        "model",
        "path",
        "previous",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--foreground", action="store_true")
    run(**vars(ap.parse_args()))
