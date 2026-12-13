"""Decode selected live-address beams with the frozen vector and amount networks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from beam_prefix import choices
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_live_address import VARIANTS
from train_pair_readout import backbone
from train_panel_vectors import load

ARMS = ("plain", *VARIANTS)
SHAPES = ("free", "late")


def selected(block):
    if choices(block["beam"]) != block["picks"]:
        raise ValueError("Bad ranking")
    j = block["picks"]["mean"]
    return block["beam"][j]["actions"] if j is not None else None


def owners(b):
    labels = {}
    paths = {}
    for m in ARMS:
        t = selected(b[m])
        k = next((name for name, u in paths.items() if t == u), m)
        labels[m] = k
        paths[k] = t
    return labels, paths


def project(task):
    f, meta, entries = task
    if not f.exists():
        steps = {}
        for m, d in entries.items():
            rules = d["rules"]
            steps[m] = {}
            for k in SHAPES:
                s = solve(
                    d[k]["drawing"], {"equal": [0] * len(rules), "independent": rules}
                )
                steps[m][k] = {p: s[p] for p in ("equal", "independent")}
        record_json(f, {**meta, "entries": entries, "steps": steps})
    x = read(f)
    if (
        any(x[k] != v for k, v in meta.items())
        or entries != x["entries"]
        or set(entries) != set(x["steps"])
    ):
        raise ValueError("Stale drawing")
    return f.name, digest(f)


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
                **pm["helpers"],
                **bm["helpers"],
                **signature(
                    (
                        "predict_live_address",
                        "draw_prefix_beam",
                        "draw_panel_vectors",
                        "train_panel_vectors",
                        "predict_receiver",
                    )
                ),
            },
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
        use, paths = owners(b)
        entries = {}
        img = x[i - 1 : i]
        for m, t in paths.items():
            if m == "plain" and i > 8:
                continue
            raw = render_choice(net, img, classifier, layers["independent"], t, i, 1.1)
            rules = raw["rules"].get("independent", [])
            ds = proposals(net, img, t, vec, classifier, raw["drawing"], rules)
            if m == "plain":
                if old["rules"] != rules or any(
                    ds[k] != old["drafts"][k] for k in SHAPES
                ):
                    raise ValueError("Failed Plain replay")
            else:
                entries[m] = {"rules": rules, **{k: ds[k] for k in SHAPES}}
        meta = {
            "rank": i,
            "source": stamp,
            "input": pf[f.name],
            "base": bf[f.name],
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
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    run(**vars(ap.parse_args()))
