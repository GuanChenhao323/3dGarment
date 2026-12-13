"""Cross causal programs, fixed gathers and equality on the same autonomous drawings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_live_address import selected
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from metric_policy_factorial import restrict
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from solve_modal_gather import fixed
from train_pair_readout import backbone
from train_panel_vectors import load

ARMS = ("plain", "joint")
METHODS = ("equal", "fixed", "pred", "late")
CTX = None


def policies(codes):
    proposed = restrict(codes)
    return {
        "equal": [0] * len(codes),
        "program_fixed": fixed(codes, 1.1),
        "program": proposed,
    }


def project(d, rules):
    answers = solve(d, rules)
    return {k: answers[k] for k in rules}


@torch.no_grad()
def worker(task):
    f, meta, b, old = task
    if f.exists():
        row = read(f)
        if any(row[k] != v for k, v in meta.items()):
            raise ValueError("Stale draw")
        return f.name, digest(f)
    net, x, classifier, receiver, vec = CTX
    i = meta["rank"]
    img = x[i - 1 : i]
    by_path = {}
    owners = {}
    entries = {}
    for m in ARMS:
        t = selected(b[m])
        codes = b["pair"][m]
        key = tuple(t or ())
        if key not in by_path:
            raw = render_choice(net, img, classifier, receiver, t, i, 1.1)
            frozen = raw["rules"].get("independent", [])
            ds = proposals(net, img, t, vec, classifier, raw["drawing"], frozen)
            if m == "plain" and (
                old["rules"] != frozen or ds["free"] != old["drafts"]["free"]
            ):
                raise ValueError("Failed baseline")
            by_path[key] = raw, frozen, ds
        raw, frozen, ds = by_path[key]
        if raw["drawing"]["status"] == "ok" and len(frozen) != len(codes):
            raise ValueError("Wrong number of operations")
        plans = policies(codes)
        if (
            m == "joint"
            and t == selected(b["plain"])
            and plans == policies(b["pair"]["plain"])
        ):
            owners[m] = "plain"
            continue
        owners[m] = m
        free = ds["free"]["drawing"]
        late = ds["late"]
        if plans["program"] != frozen:
            pred = proposals(
                net, img, t, vec, classifier, raw["drawing"], plans["program"]
            )
            if ds["free"] != pred["free"] or late.get("vectors") != pred["late"].get(
                "vectors"
            ):
                raise ValueError("Different Free vectors")
            late = pred["late"]
        closed = late["drawing"]
        answers = project(free, plans)
        step = (
            answers["program"]
            if closed == free
            else project(closed, {"program": plans["program"]})["program"]
        )
        entries[m] = {
            "plans": plans,
            "frozen": frozen,
            "free": free,
            "solutions": answers,
            "late": closed,
            "step": step,
        }
    record_json(f, {**meta, "owners": owners, "entries": entries})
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
    pm, pf = inputs(pred, "all", "predict_completed_pairs")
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
                        "predict_completed_pairs",
                        "draw_prefix_beam",
                        "draw_panel_vectors",
                        "train_panel_vectors",
                        "predict_receiver",
                        "draw_live_address",
                        "solve_modal_gather",
                        "metric_policy_factorial",
                    )
                ),
            },
            "fit": digest(fit / "done.json"),
            "pred": digest(pred / "all/done.json"),
            "base": digest(base / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    global CTX
    CTX = net, x, classifier, layers["independent"], vec
    tasks = []
    n = 8 if first else 500
    for i in range(1, n + 1):
        f = out / f"case_{i:03d}.json"
        b = checked(pred, pf, i)
        old = checked(base, bf, i)
        if b["input"] != old["path"]:
            raise ValueError("Path mismatch")
        meta = {"rank": i, "source": stamp, "input": pf[f.name], "base": bf[f.name]}
        tasks.append((f, meta, b, old))
    files = {}
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("fork")
    ) as pool:
        for k, v in pool.map(worker, tasks):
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
