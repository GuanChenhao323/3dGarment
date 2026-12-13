"""Draw a sealed weight control on the exact same blind paths as the pooled models."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_design_pool import layers, pick
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from predict_stitch_vertex import redraw
from seam_fragments import signature
from train_pair_readout import backbone, encode
from train_scaled_worst import scaled
from train_stitch_vertex import combine, features


@torch.no_grad()
def intervention(net, image, models, variants, seq, base, control):
    if base["status"] != "ok" and "geometry" not in base:
        if seq is not None:
            raise ValueError("Missing drawable path")
        return dict.fromkeys(variants, base)
    if seq is None:
        raise ValueError("Missing actions")
    h, k, v = encode(net, image, trajectory(seq)[None], torch.tensor([len(seq)]))
    (a, b), _, mask = features(h[0], k[0], v[0], seq, models)
    x = combine(a, b, "paired")
    kinds = k[0].argmax(1).tolist()
    drafts = {
        m: redraw(base["geometry"], seq, kinds, v[0], mask, layer(x))
        for m, layer in variants.items()
    }
    if drafts[control] != base:
        raise ValueError("Different coordinate replay")
    return drafts


def project(task):
    f, meta, d, rules = task
    v = solve(d, {"independent": rules})["independent"]
    record_json(f, {**meta, "drawing": d, "solution": v})
    return f.name, digest(f)


def run(
    features_path,
    data,
    serial,
    plain,
    relations,
    archive,
    receiver,
    folder,
    weight,
    pred,
    draw,
    out,
    first,
    workers,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features_path, data, serial, plain, "val")
    variants, _, small = layers(archive, receiver, folder, cfg, plain, relations)
    control = scaled(folder, weight)
    models = heads(relations, plain, cfg)
    dm, df = inputs(draw, "all", "draw_design_pool")
    pf = sealed(pred, "all")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or small
        or dm["small"]
        or cfg["paired"] != dm["paired"]
        or dm["fits"] != [digest(t / "done.json") for t in (archive, receiver, folder)]
        or dm["inputs"][0] != digest(pred / "all/done.json")
    ):
        raise ValueError("Wrong paired experiment")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **dm["helpers"],
                **signature(("train_scaled_worst", "draw_design_pool")),
            },
            "draw": digest(draw / "all/done.json"),
            "weight": digest(weight / "done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    tasks = []
    for i in range(1, 9 if first else 501):
        f = out / f"case_{i:03d}.json"
        d = checked(draw, df, i)
        if d["path"] != pf[f.name]:
            raise ValueError("Changed path")
        seq = pick(checked(pred, pf, i))
        draft = intervention(
            net,
            x[i - 1 : i],
            models,
            {"worst": variants["worst"], "scaled": control},
            seq,
            d["entries"]["worst"]["drawing"],
            "worst",
        )
        tasks.append(
            (
                f,
                {"rank": i, "source": stamp, "input": df[f.name]},
                draft["scaled"],
                d["rules"],
            )
        )
    files = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, h in pool.map(project, tasks):
            files[name] = h
            if len(files) % 100 == 0:
                print(len(files), flush=True)
    if len(files) != len(tasks):
        raise ValueError("Missing output")
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features_path",
        "data",
        "serial",
        "plain",
        "relations",
        "archive",
        "receiver",
        "folder",
        "weight",
        "pred",
        "draw",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2), default=1)
    run(**vars(ap.parse_args()))
