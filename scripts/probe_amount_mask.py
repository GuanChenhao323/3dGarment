"""Seal autonomous amount predictions before any supplied-action or reference checks."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from direct_gather_mode import finish
from draw_amount_text import directed
from draw_port_stream import checked
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from probe_amount_actions import catalog, score
from score_amount_hits import cluster
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from train_amount_hits import Readout, decode, paths
from train_amount_mask import MASKS
from train_image_amount import blocks, images, standard
from train_pair_readout import backbone

from sewable.gen.train import target_of

ARMS = ("cells_law", *MASKS)


def predict(ctx, i, t, ids):
    net, x, cls, nets, w = ctx
    if not ids:
        return {k: [] for k in ARMS}
    z = directed(net, x[i - 1 : i], t, cls)
    a = torch.stack([z[j, k] for j, k in ids])
    u = w[i - 1].expand(len(ids), -1)
    return {k: decode(model(a, u), "cells_law") for k, model in nets.items()}


def seal(ctx, draw, sealed, out, first, meta):
    dest = out / "blind"
    dest.mkdir(exist_ok=True, parents=True)
    record_json(dest / "protocol.json", meta)
    stamp = digest(dest / "protocol.json")
    if not first:
        pilot = read(dest / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot drift")
    source, previous = [read(p / "all/done.json")["files"] for p in (draw, sealed)]
    files = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        d = checked(draw, source, i)
        u = checked(sealed, previous, i)
        if u["inputs"][0] != source[name]:
            raise ValueError("Changed design")
        if not first and i <= 120:
            checked(dest, pilot["files"], i)
        else:
            ids = [(v["stitch"], v["side"]) for v in u["items"]]
            data = []
            if ids:
                codes = d["entry"]["rules"]["learned"]
                if ids != [(j, c[1]) for j, c in enumerate(codes) if c]:
                    raise ValueError("Role drift")
                p = predict(ctx, i, d["beam"][d["pick"]]["actions"], ids)
                for j, (idx, side) in enumerate(ids):
                    vals = {k: p[k][j] for k in ARMS}
                    if (
                        abs(
                            vals["cells_law"] - u["items"][j]["choices"]["cells_law"][0]
                        )
                        > 1e-8
                    ):
                        raise ValueError("Median drift")
                    data.append({"stitch": idx, "side": side, "ratios": vals})
            record_json(dest / name, {"rank": i, "source": stamp, "data": data})
        files[name] = digest(dest / name)
    finish(dest, "first" if first else "all", files)
    return files


def tables(rows):
    summary = []
    effects = []
    for tag in ("train", "val", "blind"):
        sets = [r[tag] for r in rows if r[tag]]
        if not sets:
            continue
        items = [v for g in sets for v in g]
        base = {
            "support": tag,
            "n": len(rows),
            "designs": len(sets),
            "seams": len(items),
        }
        for m in ARMS:
            hit, err = np.array([v[m] for v in items]).T
            summary.append(
                dict(
                    **base,
                    method=m,
                    hits=int(hit.sum()),
                    mae_um=round(err.mean() * 1000),
                    all_pass=sum(all(v[m][0] for v in g) for g in sets),
                )
            )
        for m, c in (
            ("tile", "cells_law"),
            ("scalar", "cells_law"),
            ("tile", "scalar"),
        ):
            obs = [
                [len(g), *np.sum([np.subtract(v[m], v[c]) for v in g], axis=0)]
                for g in sets
            ]
            for metric, scale, ci in zip(
                ("hits", "mae"), (1e6, 1e3), cluster(obs), strict=True
            ):
                delta, lo, hi = np.rint(ci * scale).astype(int)
                effects.append(
                    dict(
                        **base,
                        method=m,
                        control=c,
                        metric=metric,
                        delta=delta,
                        lo=lo,
                        hi=hi,
                    )
                )
    return {"mask.csv": summary, "mask_pairs.csv": effects}


def verify(ctx, i, row, ref):
    text = target_of(row)
    t, slots = catalog(json.loads(text))
    pred = predict(ctx, i, t, [(j, side) for j, side, *_ in slots])
    gt, graph = (
        reference(ref) if ref is not None else (parse_output(text, "program")[0], None)
    )
    return gt, score(pred, slots, gt, graph)


def pinned(items, g, d, r, gt, y):
    proposals = {v["stitch"]: v for v in items}
    if not proposals:
        return []
    trace = g["proof"][d["entry"]["owners"]["learned"]]["initial"]
    refs = {c["stitch"]: c["gt"] for c in trace["correspondence"]}
    ans = []
    for v in r["records"]:
        if v["kind"] != "other_gather":
            continue
        j = v["stitch"]
        proposed = proposals[j]
        donor = tuple(refs[j][proposed["side"]])
        receiver = tuple(refs[j][1 - proposed["side"]])
        if tuple(y[donor]["recv"]) != receiver:
            raise ValueError("Wrong teacher match")
        op = gt[1].seam_relation_for_stitch(donor, receiver)
        t = op.args["r"]
        length = gt[0].edge(donor).length()
        err = {k: length * abs(1 / t - 1 / p) for k, p in proposed["ratios"].items()}
        if abs(err["cells_law"] - v["metrics"]["cells_law"][1]) > 1e-6:
            raise ValueError("Blind error drift")
        ans.append({k: [int(z <= 3), z] for k, z in err.items()})
    return ans


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    cells,
    original,
    models,
    draw,
    sealed,
    paired,
    refs,
    grade,
    readouts,
    out,
    first,
):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Private outputs only")
    model = models / "all"
    parent = original / "all"
    m = read(model / "protocol.json")
    proof = read(model / "done.json")
    base = read(parent / "done.json")
    signed = digest(paired / "paired.json")
    if (
        m["code"] != digest(Path(__file__).with_name("train_amount_mask.py"))
        or m["baseline"] != paths(features, plain, relations, cells, signed)
        or proof["source"] != digest(model / "protocol.json")
        or proof["parent"] != digest(parent / "done.json")
        or digest(parent / "stats.pt") != base["stats"]
    ):
        raise ValueError("Model drift")
    nets = {}
    for k in ARMS:
        root, r = (parent, base) if k == "cells_law" else (model, proof)
        p = root / (k + ".pt")
        if r["models"][k]["weights"] != digest(p):
            raise ValueError("Changed parameters")
        layer = Readout()
        layer.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        nets[k] = layer.eval()
    params = torch.load(parent / "stats.pt", map_location="cpu", weights_only=True)[
        "cells"
    ]

    def context(split):
        net, x, cfg = backbone(features, data, serial, plain, split)
        return (
            net,
            x,
            heads(relations, plain, cfg),
            nets,
            standard(torch.from_numpy(images(cells, split, False)), params),
        )

    meta = {
        "code": digest(Path(__file__)),
        "models": digest(model / "done.json"),
        "sources": [digest(v / "all/done.json") for v in (draw, sealed)],
        "images": blocks(features, cells, "val", signed),
        "helpers": signature(
            (
                "train_amount_hits",
                "draw_amount_text",
                "train_image_amount",
                "train_amount_mask",
            )
        ),
    }
    val = context("val")
    files = seal(val, draw, sealed, out, first, meta)
    if (
        read(grade / "protocol.json")["source"] != meta["sources"][0]
        or read(readouts / "protocol.json")["sources"][-1] != meta["sources"][1]
    ):
        raise ValueError("Unpaired archives")
    cases = cohort(paired, refs)
    roots = draw, grade, readouts
    manifests = [read(d / "all/done.json")["files"] for d in roots]
    part = "first" if first else "all"
    record_json(
        out / "protocol.json",
        {
            "sealed": digest(out / "blind/protocol.json"),
            "sources": [digest(d / "all/done.json") for d in roots],
            "refs": digest(refs),
            "helpers": signature(
                ("probe_amount_actions", "score_amount_hits", "score_stitch_program")
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    n = 8 if first else 388
    rows = [{"rank": j + 1, "source": stamp} for j in range(n)]
    cfg = read(paired / "paired.json")
    for split, offset, ctx in (("train", 0, context("train")), ("val", 112, val)):
        path = paired / f"program.{split}.jsonl"
        if digest(path) != cfg[split]["program"]["sha256"]:
            raise ValueError("Wrong labels")
        for j, r in enumerate(itertools.islice(records(path), offset, offset + n)):
            i = offset + j + 1
            ref = cases[i - 1] if split == "val" else None
            _, y = verify(ctx, i, r, ref)
            rows[j][split] = [z["pred"] for z in y.values()]
            if ref is not None:
                d, g, v = [
                    checked(root, src, i)
                    for root, src in zip(roots, manifests, strict=True)
                ]
                if not r["design_id"] == ref["design_id"] == g["design"] == v["design"]:
                    raise ValueError("Mismatched design")
                items = checked(out / "blind", files, i)["data"]
                rows[j]["blind"] = pinned(items, g, d, v, reference(ref), y)
    keys = {}
    for row in rows:
        name = f"case_{row['rank']:03d}.json"
        record_json(out / name, row)
        keys[name] = digest(out / name)
    finish(out, part, keys, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "cells",
        "original",
        "models",
        "draw",
        "sealed",
        "paired",
        "refs",
        "grade",
        "readouts",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
