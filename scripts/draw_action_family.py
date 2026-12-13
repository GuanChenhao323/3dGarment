"""Decode action-family selections with the frozen vector and amount networks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_live_address import VARIANTS
from train_pair_readout import backbone
from train_panel_vectors import load

ARMS = ("plain", *VARIANTS)
from draw_live_address import project, selected

SHAPES = ("free", "late")


def owner(t, control):
    return next((m for m in ARMS if selected(control[m]) == t), "family")


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    folder,
    pred,
    base,
    family,
    out,
    first,
    workers,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    layers, small = receivers(fit, cfg, plain, relations, False)
    vec, short = load(folder, cfg, plain, relations, fit)
    classifier = heads(relations, plain, cfg)
    pm, pf = inputs(pred, "all", "predict_live_address")
    bm, bf = inputs(base, "all", "draw_panel_vectors")
    fm, ff = inputs(family, "all", "train_action_family")
    if fm["paired"] != pm["paired"] or fm["small"]:
        raise ValueError("Wrong family")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or small
        or short
        or pm["small"]
        or bm["small"]
        or not cfg["paired"] == pm["paired"] == bm["paired"]
        or bm["fit"] != digest(folder / "done.json")
    ):
        raise ValueError("Changed inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **fm["helpers"],
                **pm["helpers"],
                **bm["helpers"],
                **signature(
                    (
                        "train_action_family",
                        "draw_live_address",
                        "predict_live_address",
                        "draw_prefix_beam",
                        "draw_panel_vectors",
                        "train_panel_vectors",
                        "predict_receiver",
                    )
                ),
            },
            "family": digest(family / "all/done.json"),
            "fit": digest(fit / "done.json"),
            "pred": digest(pred / "all/done.json"),
            "base": digest(base / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    tasks = []
    n = 8 if first else 500
    for i in range(1, n + 1):
        f = out / f"case_{i:03d}.json"
        b = checked(pred, pf, i)
        old = checked(base, bf, i)
        if b["input"] != old["path"]:
            raise ValueError("Path mismatch")
        fam = checked(family, ff, i)
        if fam["fit"] != digest(family / "done.json"):
            raise ValueError("Stale predictor")
        path = selected(fam)
        use = owner(path, b)
        paths = {"family": path} if use == "family" or i <= 8 else {}
        entries = {}
        img = x[i - 1 : i]
        for m, t in paths.items():
            raw = render_choice(net, img, classifier, layers["independent"], t, i, 1.1)
            rules = raw["rules"].get("independent", [])
            ds = proposals(net, img, t, vec, classifier, raw["drawing"], rules)
            if use == "plain" and (
                old["rules"] != rules or any(ds[k] != old["drafts"][k] for k in SHAPES)
            ):
                raise ValueError("Failed Plain replay")
            if use == "family":
                entries[m] = {"rules": rules, **{k: ds[k] for k in SHAPES}}
        meta = {
            "rank": i,
            "source": stamp,
            "input": pf[f.name],
            "base": bf[f.name],
            "family": ff[f.name],
            "use": use,
        }
        tasks.append((f, meta, entries))
    files = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, v in pool.map(project, tasks):
            files[k] = v
            if len(files) % 50 == 0:
                print(len(files), flush=True)
    if len(files) != n:
        raise ValueError("Missing cases")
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
        "folder",
        "pred",
        "base",
        "family",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    run(**vars(ap.parse_args()))
