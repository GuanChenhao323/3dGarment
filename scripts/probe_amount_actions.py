"""Privileged action diagnostic, always separate from the generated-plan comparison."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import supervision
from audit_stitch_novelty import records
from direct_gather_mode import finish
from draw_amount_text import directed
from draw_port_stream import checked
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from score_amount_hits import cluster
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from train_amount_hits import MODES, Readout, decode, paths
from train_image_amount import blocks, images, lifted, standard
from train_pair_readout import backbone

from sewable.gen.train import target_of


def catalog(obj):
    geo, t, _, _, _, order, labels = supervision(obj)
    names = {
        a["name"]: b["name"] for a, b in zip(geo["panels"], obj["panels"], strict=True)
    }
    slots = []
    for j, k in enumerate(order):
        c = labels[k]
        if not c or c[0] != "gather":
            continue
        a, b = geo["stitches"][j][:2]
        donor, recv = [(names[p], v) for p, v in ((a, b) if c[1] == 0 else (b, a))]
        slots.append((j, c[1], donor, recv, c[2]))
    if len({s[2] for s in slots}) != len(slots):
        raise ValueError("Repeated donors")
    return t, slots


def match(records, initial, rows):
    mapped = {k["stitch"]: k for k in initial}
    out = []
    for rec in records:
        if rec["kind"] != "other_gather":
            continue
        links = mapped[rec["stitch"]]["gt"]
        hits = [rows[tuple(v)] for v in links if tuple(v) in rows]
        if len(hits) != 1 or tuple(hits[0]["recv"]) not in map(tuple, links):
            raise ValueError("Ambiguous teacher address")
        before = {m: rec["metrics"][m][:2] for m in MODES}
        out.append(
            {"stitch": rec["stitch"], "teacher": hits[0]["pred"], "blind": before}
        )
    return out


def predict(net, x, cls, ctx, nets, norm, t, slots):
    if not slots:
        return {}
    state = directed(net, x, t, cls)
    a = torch.stack([state[j, side] for j, side, *_ in slots])
    z = lifted(standard(a, norm["edge"]))
    return {
        m: decode(nets[m](a, z if m.startswith("edge") else ctx.expand(len(a), -1)), m)
        for m in MODES
    }


def score(pred, slots, gt, graph):
    rows = {}
    for i, (_, _, donor, recv, t) in enumerate(slots):
        if graph is not None:
            z = graph.seam_relation_for_stitch(donor, recv)
            if (
                z.type != "gather"
                or tuple(z.args["a"]) != donor
                or abs(z.args["r"] - t) > 1e-8
            ):
                raise ValueError("Wrong teacher instruction")
        if abs(t - 1.1) <= 1e-6:
            continue
        length = gt.edge(donor).length()
        errors = {m: length * abs(1 / t - 1 / u[i]) for m, u in pred.items()}
        rows[donor] = {
            "recv": recv,
            "pred": {m: [int(v <= 3), v] for m, v in errors.items()},
        }
    return rows


def tables(rows):
    scores = []
    changes = []
    for tag in ("train", "val", "matched_teacher", "matched_blind"):
        if tag.startswith("matched"):
            items = [[v[tag.split("_")[1]] for v in q["val"]["paired"]] for q in rows]
        else:
            items = [q[tag]["all"] for q in rows]
        x = [v for g in items for v in g]
        if not x:
            continue
        for m in MODES:
            hits, errors = np.array([v[m] for v in x]).T
            scores.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(rows),
                    "designs": sum(map(bool, items)),
                    "seams": len(x),
                    "hits": int(hits.sum()),
                    "rate_ppm": round(hits.mean() * 1e6),
                    "mae_um": round(errors.mean() * 1000),
                    "all_pass": sum(bool(g) and all(v[m][0] for v in g) for g in items),
                }
            )
    groups = [q["val"]["paired"] for q in rows if q["val"]["paired"]]
    if groups:
        for m in MODES:
            diff = [
                np.array([np.subtract(v["teacher"][m], v["blind"][m]) for v in g])
                for g in groups
            ]
            z = cluster([[len(v), *v.sum(0)] for v in diff])
            x = np.concatenate(diff)
            for k, (name, f) in enumerate((("hits", 1e6), ("mae", 1000))):
                val, lo, hi = np.rint(z[k] * f).astype(int)
                changes.append(
                    {
                        "method": m,
                        "metric": name,
                        "designs": len(groups),
                        "seams": len(x),
                        "higher": int((x[:, k] > 1e-7).sum()),
                        "lower": int((x[:, k] < -1e-7).sum()),
                        "delta": val,
                        "lo": lo,
                        "hi": hi,
                    }
                )
    result = {"actions.csv": scores}
    if changes:
        result["action_pairs.csv"] = changes
    return result


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    cells,
    models,
    paired,
    refs,
    draw,
    graded,
    sealed,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Private output only")
    inputs = (features, data, serial, plain)
    fit = models / "all"
    proof = read(fit / "done.json")
    m = read(paired / "paired.json")
    roots = (graded, sealed)
    src = [read(r / "all/done.json") for r in roots]
    hashes = [digest(r / "all/done.json") for r in roots]
    if read(sealed / "protocol.json")["sources"][1] != hashes[0] or read(
        graded / "protocol.json"
    )["refs"] != digest(refs):
        raise ValueError("Different validation draws")
    for r, meta in zip(roots, src, strict=True):
        if digest(r / "protocol.json") != meta["source"]:
            raise ValueError("Unsealed inputs")
    drawfiles = read(draw / "all/done.json")["files"]
    if read(graded / "protocol.json")["source"] != digest(draw / "all/done.json"):
        raise ValueError("Wrong drawings")
    paired_sha = digest(paired / "paired.json")
    if (
        proof["source"] != digest(fit / "protocol.json")
        or read(fit / "protocol.json")
        != paths(features, plain, relations, cells, paired_sha)
        or digest(fit / "stats.pt") != proof["stats"]
    ):
        raise ValueError("Wrong study")
    norm = torch.load(fit / "stats.pt", map_location="cpu", weights_only=True)
    nets = {}
    for key in MODES:
        f = fit / (key + ".pt")
        if digest(f) != proof["models"][key]["weights"]:
            raise ValueError("Weights changed")
        net = Readout()
        net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        nets[key] = net.eval()
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "models": digest(fit / "done.json"),
            "sources": hashes,
            "paired": paired_sha,
            "images": blocks(features, cells, "val", paired_sha),
            "helpers": signature(
                (
                    "score_amount_hits",
                    "draw_amount_text",
                    "train_amount_hits",
                    "train_image_amount",
                    "score_stitch_program",
                    "anonymous_pattern",
                    "score_coupled_images",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    n = 8 if first else 388
    old = []
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot changed")
        old = [checked(out, pilot["files"], i) for i in range(1, 9)]
    rows = [{"rank": i, "source": stamp} for i in range(1, n + 1)]
    cases = cohort(paired, refs)
    for split, offset in (("train", 0), ("val", 112)):
        net, x, cfg = backbone(*inputs, split)
        cls = heads(relations, plain, cfg)
        path = paired / f"program.{split}.jsonl"
        if cfg["paired"] != paired_sha or digest(path) != m[split]["program"]["sha256"]:
            raise ValueError("Changed split")
        w = standard(torch.from_numpy(images(cells, split, False)), norm["cells"])
        for j, r in enumerate(itertools.islice(records(path), offset, offset + n)):
            i = offset + j + 1
            if r["split"] != split:
                raise ValueError("Changed split")
            if old and j < 8:
                rows[j][split] = old[j][split]
                continue
            text = target_of(r)
            t, slots = catalog(json.loads(text))
            pred = predict(net, x[i - 1 : i], cls, w[i - 1], nets, norm, t, slots)
            if split == "train":
                gt = parse_output(text, "program")[0]
                graph = None
            else:
                ref = cases[i - 1]
                if any(ref[k] != r[k] for k in ("images", "garment_id", "design_id")):
                    raise ValueError("Misaligned targets")
                gt, graph = reference(ref)
            y = score(pred, slots, gt, graph)
            row = {
                "rank": i,
                "design": r["design_id"],
                "all": [z["pred"] for z in y.values()],
            }
            if split == "val":
                g, v = [
                    checked(root, s["files"], i)
                    for root, s in zip(roots, src, strict=True)
                ]
                if not g["design"] == v["design"] == r["design_id"]:
                    raise ValueError("Changed design")
                source = []
                if v["records"]:
                    d = checked(draw, drawfiles, i)
                    if g["input"] != drawfiles[f"case_{i:03d}.json"]:
                        raise ValueError("Wrong alias")
                    key = d["entry"]["owners"]["learned"]
                    source = g["proof"][key]["initial"]["correspondence"]
                row["paired"] = match(v["records"], source, y)
            rows[j][split] = row
            if j % 64 == 63:
                print(split, j + 1, flush=True)
    files = {}
    for row in rows:
        name = f"case_{row['rank']:03d}.json"
        record_json(out / name, row)
        files[name] = digest(out / name)
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "cells",
        "models",
        "paired",
        "refs",
        "draw",
        "graded",
        "sealed",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
