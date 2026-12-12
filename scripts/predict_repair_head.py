"""Replay frozen image-only generations and change only predicted local vertex coordinates."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import FREE
from predict_anonymous import models_and_data, reconstruct, trajectory
from predict_stitch_program import digest, read, record_json
from repair_training import ARMS, VertexHead, links
from score_stitch_program import ERRORS, parse_output
from summarize_visual_mates import write
from train_repair_head import frozen, sources

from sewable.gen.stitch_program import compact


def heads(root, proof, source):
    cfg = read(root / "protocol.json")
    seal = read(root / "done.json")
    if (
        cfg["sources"] != sources()
        or cfg["backbone"] != proof
        or cfg["training"]["source"] != source
        or seal["config"] != digest(root / "protocol.json")
    ):
        raise ValueError("Changed training protocol")
    result = {}
    for a in ARMS:
        path = root / a / "done.json"
        ck = root / a / "final.pt"
        d = read(path)
        if (
            d["source"] != seal["config"]
            or d["arm"] != a
            or d["orders"] != cfg["orders"]
            or digest(path) != seal["results"][a]
            or d["weights"] != digest(ck)
        ):
            raise ValueError("Unpaired head")
        model = VertexHead()
        model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        result[a] = model.eval()
    return result


def motion(base, proposal):
    if any(base[k] != proposal[k] for k in ("meta", "stitches")):
        raise ValueError("Different plan")
    moves = []
    for a, b in zip(base["panels"], proposal["panels"], strict=True):
        if any(a[k] != b[k] for k in ("name", "edges", "place")):
            raise ValueError("Unexpected drawing change")
        v, w = (np.array(p["verts"]) for p in (a, b))
        if v.shape != w.shape or not np.isfinite(w).all():
            raise ValueError("Invalid vertices")
        moves.extend(abs(w - v).sum(1))
    return {
        "mean_vertex_um": round(1000 * np.mean(moves)),
        "max_vertex_um": round(1000 * max(moves)),
    }


@torch.no_grad()
def redraw(nets, models, x, action, d, r):
    if r["rank"] != d["rank"] or r["status"] != d["status"]:
        raise ValueError("Different order")
    if d["status"] != "ok":
        return {k: {"rank": d["rank"], "status": d["status"]} for k in models}
    tokens = action["actions"]
    steps = trajectory(tokens)[None]
    lens = torch.tensor([len(tokens)])
    h, k, v, rule = frozen(nets["program"], x, steps, lens)
    rules = {
        "program": rule[0].numpy(),
        "geometry": nets["geometry"](x, steps, lens)[3][0].numpy(),
    }

    def make(values):
        g, codes = reconstruct(tokens, k[0].numpy(), values.numpy(), rules)
        if any(r[key] != val for key, val in codes.items()):
            raise ValueError("Rules changed")
        return g

    if make(v[0]) != d["geometry"]:
        raise ValueError("Failed to reproduce original image prediction")
    keep = steps[0, :, 0] >= FREE
    graph = torch.from_numpy(links(tokens))
    result = {}
    for a, head in models.items():
        value = v[0].clone()
        value[keep, :2] = head(h[0, keep], graph, v[0, keep, :2])
        g = make(value)
        row = dict(rank=d["rank"], status="ok", geometry=g, **motion(d["geometry"], g))
        try:
            parse_output(compact(g), "geometry")
        except ERRORS as e:
            row.update(status="generation_rejected", reason=str(e))
        result[a] = row
    return result


def run(features, data, serial, pred, fit, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    nets, x, proofs = models_and_data(features, data, serial)
    source = digest(serial / "protocol.json")
    models = heads(fit, proofs["program"], source)
    spec = read(pred / "protocol.json")
    if (
        spec["training"] != proofs
        or spec["model"] != source
        or spec["code"] != digest(Path(__file__).with_name("predict_anonymous.py"))
    ):
        raise ValueError("Mismatched predictions")
    streams = []
    for key in ("actions", "draw", "rules"):
        rel = "program/legal/" + key + ".json"
        if digest(pred / rel) != spec["files"][rel]:
            raise ValueError("Changed input")
        streams.append(read(pred / rel))
    results = {a: [] for a in ARMS}
    for i, (action, d, r) in enumerate(zip(*streams, strict=True)):
        if d["rank"] != i + 1:
            raise ValueError("Missing drawing")
        for a, row in redraw(nets, models, x[i : i + 1], action, d, r).items():
            results[a].append(row)
    if len(streams[0]) != (32 if spec["pilot"] else 500):
        raise ValueError("Incomplete generation")
    out.mkdir(parents=True, exist_ok=True)
    counts = []
    files = {}
    for a, rows in results.items():
        path = out / (a + ".json")
        record_json(path, rows)
        files[a] = digest(path)
        stats = Counter(t["status"] for t in rows)
        counts.append(
            dict(
                arm=a,
                n=len(rows),
                **{
                    k: stats[k]
                    for k in ("ok", "limit", "illegal", "generation_rejected")
                },
            )
        )
    write(out / "summary.csv", counts)
    record_json(
        out / "sealed.json",
        {
            "code": digest(Path(__file__)),
            "models": digest(fit / "done.json"),
            "input": digest(pred / "protocol.json"),
            "files": files,
            "paired": spec["paired"],
        },
    )
    print("complete", counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "pred", "fit", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
