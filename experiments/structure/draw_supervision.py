"""Coordinate decoding for control plans, sharing only identical image and action streams."""

import argparse
import json
from pathlib import Path

import torch
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from experiments.structure import draw_height_programs as prior
from experiments.structure import predict_height_controls as plans
from sewable.gen.stitch_program import compact

old = prior.old
STUDY = "draw_supervision"
SPEC = plans.train.SPEC
ARMS = plans.train.ARMS


def groups(source):
    if set(source) != set(ARMS):
        raise ValueError("Wrong controls")
    owners = {}
    streams = {}
    active = {}
    for k in ARMS:
        p = source[k]
        t = p.get("actions")
        if not t:
            if "failure" not in p:
                raise ValueError("Missing plan")
            owners[k] = None
            continue
        if k != "shuffled" and p["operations"] != p["mode"]:
            raise ValueError("Hidden semantics in geometry control")
        key = streams.setdefault(tuple(t), k)
        owners[k] = key
        r = active.setdefault(
            key,
            {
                "actions": t,
                "stitches": p["stitches"],
                "rules": {"equal": [0] * len(p["stitches"])},
            },
        )
        if r["stitches"] != p["stitches"] or any(
            len(p[u]) != len(p["stitches"]) for u in ("mode", "operations")
        ):
            raise ValueError("Address drift")
        for tag, col in (("mode", "mode"), ("predicted", "operations")):
            r["rules"][k + "_" + tag] = p[col]
    return owners, active


def generate(ctx, i, items, sig):
    row, prior_draw, source, regional, typed, legacy, draw, neutral = items
    if row["input"] != sig["height_draw"] or any(
        prior_draw["input"][k] != sig[k] for k in prior.ARCHIVES
    ):
        raise ValueError("Different images")
    original = {**source["plans"], "regional": regional["plans"]["typed"]}
    saved, records = prior.collect(original)
    if saved != prior_draw["owners"]:
        raise ValueError("Changed original owner")
    seen = {tuple(g["actions"]): k for k, g in records.items()}
    owners, active = groups(row["plans"])
    entries = {}
    for k, g in active.items():
        t = g["actions"]
        match = seen.get(tuple(t))
        joint = t == legacy["plans"]["joint"]["actions"]
        cache = {"rules": {}, "solutions": {}}
        if match is not None:
            z = prior_draw["entries"][match]
            d = z["drawing"]
            if d["status"] == "ok":
                cache = {name: z[name] for name in cache}
        elif joint:
            d = draw["drawings"][draw["owners"]["joint"]]["free"]["drawing"]
            if d["status"] == "ok":
                cache = prior.exe.cache(neutral, typed)
        else:
            d = prior.free(ctx, i, t)
        if (
            i <= 8
            and (joint or match is not None)
            and compact(prior.free(ctx, i, t)) != compact(d)
        ):
            raise ValueError("Reused coordinates differ")
        r = {"baseline": int(joint), "previous": match, "drawing": d}
        if d["status"] == "ok":
            if d["geometry"]["stitches"] != g["stitches"]:
                raise ValueError("Different sewing plan")
            r.update(prior.exe.legacy.transfer(d, cache, g["rules"]))
        entries[k] = r
    return {"owners": owners, "entries": entries}


def stage(root, study, tag, full, published, process, tables=None):
    old.private(root)
    arc = {k: old.bind(root / k, h) for k, h in tag["archives"].items()}
    out = root / study
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", tag)
    if read(out / "protocol.json") != tag:
        raise ValueError("Protocol drift")
    if full and tables is None:
        old.base.check(out, "first")
    h = digest(out / "protocol.json")
    rows = []
    for i in range(1, 501 if full else 9):
        name = f"case_{i:03d}.json"
        sig = {k: v[name] for k, v in arc.items()}
        p = out / name
        if i > 8 and not published and p.exists():
            row = read(p)
            if row.pop("source") != h or row["rank"] != i or row["input"] != sig:
                raise ValueError("Restart drift")
        else:
            items = [old.checked(root / k, v, i) for k, v in arc.items()]
            row = {"rank": i, "input": sig, **process(i, items, sig)}
            if not published and not p.exists():
                tmp = p.with_suffix(".pending")
                try:
                    record_json(tmp, json.loads(compact({"source": h, **row})))
                    tmp.replace(p)
                finally:
                    tmp.unlink(missing_ok=True)
        rows.append(row)
        if i == 8:
            prior.model.save(out, "first", rows, published)
        if i % 25 == 0:
            print(i, flush=True)
    if full:
        prior.model.save(out, "all", rows, published, tables(rows) if tables else None)


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior_weights,
    trained,
    root,
    paired,
    predictions,
    drawings,
    full,
    published,
):
    old.private(root)
    source = read(root / prior.STUDY / "protocol.json")
    cfg = read(root / plans.STUDY / "protocol.json")
    weights = [
        digest(p / "done.json") for p in (plain, relations, fit, prior_weights, trained)
    ]
    if (
        source["weights"] != weights
        or source["archives"] != prior.ARCHIVES
        or source["code"] != digest(Path(prior.__file__))
        or cfg["code"] != digest(Path(plans.__file__))
        or cfg["spec"] != digest(SPEC)
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["paired"] != source["paired"]
    ):
        raise ValueError("Unmatched generation")
    parents = {plans.STUDY: predictions, prior.STUDY: drawings, **prior.ARCHIVES}
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "archives": parents,
        "weights": weights,
        "paired": cfg["paired"],
        "modules": [
            digest(Path(m.__file__))
            for m in (plans, prior, old, prior.model, prior.exe)
        ],
        "helpers": signature(
            (
                "draw_panel_vectors",
                "draw_prefix_beam",
                "predict_receiver",
                "solve_local_seam_graph",
                "train_panel_vectors",
                "train_pair_readout",
                "transfer_typed_links",
            )
        ),
    }
    ctx = prior.model.context(
        features, data, serial, plain, relations, fit, prior_weights, trained, paired
    )
    stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: generate(ctx, i, items, sig),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior_weights",
        "trained",
        "root",
        "paired",
    ):
        p.add_argument(k, type=Path)
    for k in ("predictions", "drawings"):
        p.add_argument(k)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
