"""Blind coordinate intervention on frozen mean-scored paths before independent grading."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from beam_prefix import choices
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_prefix_beam import render_choice, sources
from grade_stitch_vertex import sealed
from predict_anonymous import trajectory
from predict_inverse_gather import prior
from predict_pair_readout import heads
from predict_part_aux import helpers
from predict_receiver import load, solve
from predict_stitch_program import digest, read, record_json
from predict_stitch_vertex import redraw
from seam_fragments import signature
from train_design_pool import MODES
from train_design_pool import sources as training
from train_pair_readout import backbone, encode
from train_stitch_vertex import Vertex, combine, features
from transfer_vertex import load as original

ARMS = ("paired", *MODES)
ALL = ("direct", *ARMS)


def require_identical(a, b):
    x, y = a.state_dict(), b.state_dict()
    if not x or x.keys() != y.keys() or any(not torch.equal(x[k], y[k]) for k in x):
        raise ValueError("Direct control changed")


def layers(archive, receiver, folder, cfg, plain, relations):
    baseline, small = original(archive, cfg, plain, relations)
    joint, other = load(receiver, cfg, plain, relations, True)
    require_identical(baseline["direct"], joint["independent"].vertex)
    meta = read(folder / "protocol.json")
    done = read(folder / "done.json")
    if (
        meta["code"] != digest(Path(__file__).with_name("train_design_pool.py"))
        or meta["helpers"] != training()
        or not small == other == meta["small"]
        or meta["paired"] != cfg["paired"]
        or meta["plain"] != digest(plain / "done.json")
        or meta["relations"] != digest(relations / "done.json")
        or meta["orders"] != read(archive / "protocol.json")["orders"]
        or done["source"] != digest(folder / "protocol.json")
        or set(done["files"]) != set(MODES)
    ):
        raise ValueError("Different training runs")
    result = {"paired": baseline["paired"]}
    for m, h in done["files"].items():
        mark = folder / (m + ".json")
        weight = mark.with_suffix(".pt")
        info = read(mark)
        if (
            digest(mark) != h
            or info["source"] != done["source"]
            or info["mode"] != m
            or info["weights"] != digest(weight)
            or len(info["history"]) != len(meta["orders"])
        ):
            raise ValueError("Changed fit")
        layer = Vertex()
        layer.load_state_dict(torch.load(weight, weights_only=True, map_location="cpu"))
        result[m] = layer.eval()
    return result, joint["independent"], small


def pick(row):
    b = row["plain"]
    if len(b["beam"]) > 8 or choices(b["beam"]) != b["picks"]:
        raise ValueError("Changed selection")
    j = b["picks"]["mean"]
    return b["beam"][j]["actions"] if j is not None else None


def prior_entry(d, old):
    s = d["use"]["sum"]
    if s == "prefix":
        return old["independent"]["drawing"], old["rules"].get("independent", [])
    if s != "sum":
        raise ValueError("Unknown selection")
    z = d["entries"][s]
    return z["drawing"], z["rules"].get("independent", [])


@torch.no_grad()
def redraw_all(net, image, models, variants, seq, base):
    if base["status"] != "ok":
        if seq is not None and "geometry" in base:
            raise ValueError("Direct-only rejection needs separate redraw")
        return dict.fromkeys(ARMS, base)
    h, k, v = encode(net, image, trajectory(seq)[None], torch.tensor([len(seq)]))
    (a, b), _, mask = features(h[0], k[0], v[0], seq, models)
    x = combine(a, b, "paired")
    return {
        m: redraw(
            base["geometry"], seq, k[0].argmax(1).tolist(), v[0], mask, variants[m](x)
        )
        for m in ARMS
    }


def project(task):
    path, meta, drawings, rules = task
    if not path.exists():
        entries = {}
        for m, d in drawings.items():
            solution = solve(d, {"independent": rules})["independent"]
            entries[m] = {"drawing": d, "solution": solution}
        record_json(path, {**meta, "rules": rules, "entries": entries})
    row = read(path)
    if (
        any(row[k] != v for k, v in meta.items())
        or row["rules"] != rules
        or set(row["entries"]) != set(ARMS)
        or any(row["entries"][k]["drawing"] != d for k, d in drawings.items())
    ):
        raise ValueError("Stale projection")
    return path.name, digest(path)


def run(
    features_path,
    data,
    serial,
    plain,
    relations,
    archive,
    receiver,
    folder,
    pred,
    base,
    draw,
    out,
    first,
    workers,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features_path, data, serial, plain, "val")
    variants, ref, small = layers(archive, receiver, folder, cfg, plain, relations)
    models = heads(relations, plain, cfg)
    pm = read(pred / "protocol.json")
    pf = sealed(pred, "all")
    _, bf = prior(base)
    dm, df = inputs(draw, "all", "verify_part_aux")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or (small and not first)
        or pm["small"]
        or pm["paired"] != cfg["paired"]
        or pm["helpers"] != helpers()
        or dm["base"] != digest(base / "all/done.json")
        or dm["pred"] != digest(pred / "protocol.json")
        or (not small and dm["fit"] != digest(receiver / "done.json"))
    ):
        raise ValueError("Wrong inference inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **sources(),
                **training(),
                **signature(
                    (
                        "train_design_pool",
                        "predict_part_aux",
                        "draw_prefix_beam",
                        "verify_part_aux",
                        "predict_receiver",
                        "compare_vertex_transfer",
                    )
                ),
            },
            "paired": cfg["paired"],
            "small": small,
            "fits": [digest(v / "done.json") for v in (archive, receiver, folder)],
            "inputs": [digest(v / "all/done.json") for v in (pred, base, draw)],
        },
    )
    stamp = digest(out / "protocol.json")
    tasks = []
    n = 8 if first else 500
    for i in range(1, n + 1):
        f = out / f"case_{i:03d}.json"
        seq = pick(checked(pred, pf, i))
        direct = render_choice(net, x[i - 1 : i], models, ref, seq, i, 1.1)
        d = checked(draw, df, i)
        prev = checked(base, bf, i)
        if d["pred"] != pf[f.name] or d["old"] != bf[f.name]:
            raise ValueError("Case mismatch")
        original = direct["drawing"]
        rules = direct["rules"].get("independent", [])
        if not small:
            prior_d, prior_rules = prior_entry(d, prev)
            if original != prior_d or rules != prior_rules:
                raise ValueError("Direct replay mismatch")
        drafts = redraw_all(net, x[i - 1 : i], models, variants, seq, original)
        tasks.append(
            (
                f,
                {"rank": i, "source": stamp, "draw": df[f.name], "path": pf[f.name]},
                drafts,
                rules,
            )
        )
    files = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, v in pool.map(project, tasks):
            files[k] = v
            if len(files) % 50 == 0:
                print(len(files), flush=True)
    if len(files) != n:
        raise ValueError("Missing designs")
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
        "pred",
        "base",
        "draw",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
