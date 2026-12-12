"""Use generated prefix actions and fixed predicted gather codes for every coordinate head."""

import argparse
from pathlib import Path

import torch
from compare_visible_repairs import pair
from draw_port_stream import archive, checked
from free_pair_readout import project
from metric_policy_factorial import restrict
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_remaining_counts import BLIND, verify
from predict_stitch_program import digest, read, record_json
from predict_stitch_vertex import decoders, redraw
from score_stitch_program import parse_output
from seam_fragments import signature
from train_pair_readout import backbone, encode
from train_reachable_vertex import MODES
from train_stitch_vertex import Vertex, combine, features, helpers

from sewable.gen.stitch_program import compact, expand


def sources():
    return signature(
        (
            "predict_anonymous",
            "predict_stitch_vertex",
            "train_reachable_vertex",
            "draw_port_stream",
            "predict_remaining_counts",
            "free_pair_readout",
            "metric_policy_factorial",
            "run_free_boundary",
            "free_boundary_lengths",
            "score_stitch_program",
        )
    )


def models(fit, plain, relations, cfg):
    meta = read(fit / "protocol.json")
    done = read(fit / "done.json")
    stamp = digest(fit / "protocol.json")
    if (
        meta["code"] != digest(Path(__file__).with_name("train_reachable_vertex.py"))
        or meta["helpers"] != helpers()
        or meta["plain"] != digest(plain / "done.json")
        or meta["relations"] != digest(relations / "done.json")
        or done["source"] != stamp
        or (
            not meta["small"]
            and (meta["n"] != 10000 or meta["orders"] != cfg["orders"])
        )
    ):
        raise ValueError("Wrong training")
    result = {}
    for m in MODES:
        marker = fit / (m + ".json")
        proof = read(marker)
        path = fit / (m + ".pt")
        if (
            proof["mode"] != m
            or done["files"][m] != digest(marker)
            or proof["weights"] != digest(path)
            or proof["source"] != stamp
            or len(proof["history"]) != len(meta["orders"])
        ):
            raise ValueError("Changed head")
        layer = Vertex()
        layer.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        result[m] = layer.eval()
    return result, meta["small"]


def solve(d, codes):
    if d["status"] != "ok":
        return {"status": "generation_rejected"}
    g = d["geometry"]
    p = parse_output(compact(g), "geometry")[0]
    active = restrict(codes)
    # Match the original solver's canonical endpoint ordering for pure equality.
    ops = (
        sorted(expand(g, active), key=lambda s: pair(*s[1:3]))
        if any(active)
        else [["seam_equal", *k] for k in sorted(pair(s.a, s.b) for s in p.stitches)]
    )
    return project({"program": ops}, p)["program"]


@torch.no_grad()
def run(
    images, data, serial, plain, relations, blind, oldfit, old, solved, fit, out, first
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    net, x, cfg = backbone(images, data, serial, plain, "val")
    labels = heads(relations, plain, cfg)
    controls, tiny = decoders(oldfit, plain, relations)
    layers, small = models(fit, plain, relations, cfg)
    meta, files = archive(old, "predict_stitch_vertex")
    prior, sf = archive(solved, "solve_stitch_vertex")
    if (
        tiny
        or (small and not first)
        or len(x) != 500
        or meta["fit"] != digest(oldfit / "done.json")
        or meta["paired"] != cfg["paired"]
        or meta["blind"] != digest(blind / "done.json")
        or prior["input"] != digest(old / "protocol.json")
    ):
        raise ValueError("Wrong inputs")
    verify(blind, BLIND)
    paths = read(blind / "prefix/paths.json")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": sources(),
            "small": small,
            "fit": digest(fit / "done.json"),
            "vertex": digest(old / "all/done.json"),
            "solve": digest(solved / "all/done.json"),
            "paired": cfg["paired"],
        },
    )
    stamp = digest(out / "protocol.json")
    proof = {}
    n = 8 if first else 500
    for i in range(1, n + 1):
        name = f"case_{i:03d}.json"
        a = checked(old, files, i)
        dest = out / name
        if not dest.exists():
            tokens = paths[i - 1]["actions"]
            h, k, v = encode(
                net, x[i - 1 : i], trajectory(tokens)[None], torch.tensor([len(tokens)])
            )
            (base, sides), _, mask = features(h[0], k[0], v[0], tokens, labels)
            z = combine(base, sides, "paired")

            def drawing(layer, a=a, tokens=tokens, k=k, v=v, mask=mask, z=z):
                return redraw(
                    a["prefix"]["geometry"],
                    tokens,
                    k[0].argmax(1).tolist(),
                    v[0],
                    mask,
                    layer(z),
                )

            ctrl = drawing(controls["paired"])
            codes = a["rules"]["program"]
            if ctrl != a["paired"]:
                raise ValueError("Paired geometry changed")
            if i <= 8 and compact(solve(ctrl, codes)) != compact(
                checked(solved, sf, i)["paths"]["paired"]["program"]
            ):
                raise ValueError("Different policy")
            row = {"source": stamp, "rank": i, "vertex": files[name]}
            for m, layer in layers.items():
                d = drawing(layer)
                row[m] = {"drawing": d, "solution": solve(d, codes)}
            record_json(dest, row)
        r = read(dest)
        if r["source"] != stamp or r["rank"] != i or r["vertex"] != files[name]:
            raise ValueError("Wrong record")
        proof[name] = digest(dest)
        if i % 25 == 0:
            print(i, flush=True)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    record_json(folder / "done.json", {"source": stamp, "files": proof})
    print("complete", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "images",
        "data",
        "serial",
        "plain",
        "relations",
        "blind",
        "oldfit",
        "old",
        "solved",
        "fit",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
