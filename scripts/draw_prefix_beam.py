"""Render blind beam choices and reuse exact prefix outputs for unchanged paths."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import torch
from anonymous_pattern import decode_rule
from beam_prefix import archive
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_anonymous import trajectory
from predict_inverse_gather import prior
from predict_pair_readout import heads
from predict_receiver import helpers as receiver_sources
from predict_receiver import load, solve
from predict_serial_plain import render
from predict_stitch_program import digest, read, record_json
from predict_stitch_vertex import redraw
from probe_vertex_amount import replace_ratio
from seam_fragments import signature
from solve_modal_gather import fixed
from train_pair_readout import backbone, encode
from train_stitch_vertex import combine, features, links

SELECT = ("sum", "mean")
RULES = ("equal", "program_fixed", "independent")


def sources():
    return {
        **receiver_sources(),
        **signature(
            (
                "beam_prefix",
                "beam_anonymous",
                "predict_inverse_gather",
                "predict_serial_plain",
            )
        ),
    }


def paths(row):
    # An empty beam is a failed design even if the original prefix succeeded.
    history = {tuple(row["one"][0]["actions"]) if row["one"] else None: "prefix"}
    out, plan = {}, {}
    for m in SELECT:
        j = row["picks"][m]
        key = None if j is None else tuple(row["beam"][j]["actions"])
        if key not in history:
            plan[m] = list(key) if key is not None else None
            history[key] = m
        out[m] = history[key]
    return out, plan


@torch.no_grad()
def render_choice(net, x, classifier, layer, tokens, rank, value):
    if tokens is None:
        return {"drawing": {"status": "limit"}, "rules": {}}
    raw = render(net, x, {"status": "ok", "actions": tokens}, rank)
    if raw["status"] != "ok":
        return {"drawing": raw, "rules": {}}
    h, k, v = encode(net, x, trajectory(tokens)[None], torch.tensor([len(tokens)]))
    (base, sides), logits, mask = features(h[0], k[0], v[0], tokens, classifier)
    prog = logits["program"]
    codes = [decode_rule(s) for s in prog.numpy()]
    idx, nxt, *_ = links(tokens)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack([a, nxt[a]], 1)]
    pred, _, amount = layer(combine(base, sides, "paired"), edges, prog, False)
    d = redraw(raw["geometry"], tokens, k[0].argmax(1).tolist(), v[0], mask, pred)
    scores = prog.clone()
    scores[:, 8:] = amount
    rules = {
        "equal": [0] * len(codes),
        "program_fixed": fixed(codes, value),
        "independent": replace_ratio(codes, scores.numpy()),
    }
    return {"drawing": d, "rules": rules}


def solve_choices(task):
    f, meta, drafts = task
    if not f.exists():
        for x in drafts.values():
            solved = solve(x["drawing"], x["rules"])
            x["solutions"] = {k: solved[k] for k in RULES}
        record_json(f, {**meta, "entries": drafts})
    row = read(f)
    if any(row[k] != v for k, v in meta.items()) or set(row["entries"]) != set(
        meta["use"].values()
    ) - {"prefix"}:
        raise ValueError("Stale rendering")
    return f.name, digest(f)


def run(
    features_path, data, serial, plain, relations, fit, beam, old, out, first, workers
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    part = "first" if first else "all"
    net, x, cfg = backbone(features_path, data, serial, plain, "val")
    layers, _ = load(fit, cfg, plain, relations, False)
    classifier = heads(relations, plain, cfg)
    meta, items = archive(beam, part)
    oldmeta, files = prior(old)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or cfg["paired"] != meta["paired"]
        or oldmeta["paired"] != cfg["paired"]
        or oldmeta["fit"] != digest(fit / "done.json")
        or len(x) != 500
        or oldmeta["mode"] != 1.1
    ):
        raise ValueError("Wrong drawings")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": sources(),
            "fit": oldmeta["fit"],
            "input": digest(beam / "protocol.json"),
            "baseline": digest(old / "all/done.json"),
            "paired": cfg["paired"],
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {"source": stamp, "beam": digest(beam / part / "done.json")},
    )
    tasks = []
    for i, item in enumerate(items, 1):
        f = out / f"case_{i:03d}.json"
        base = checked(old, files, i)
        use, plan = paths(item)

        def draw(tokens, i=i):
            return render_choice(
                net,
                x[i - 1 : i],
                classifier,
                layers["independent"],
                tokens,
                i,
                oldmeta["mode"],
            )

        # Verify that the exact original vertex head is used even for changed choices.
        if item["one"]:
            replay = draw(item["one"][0]["actions"])
            if replay["drawing"] != base["independent"]["drawing"] or any(
                replay["rules"][k] != base["rules"][k] for k in RULES
            ):
                raise ValueError("Coordinate or amount replay differs")
        elif base["independent"]["drawing"]["status"] == "ok":
            raise ValueError("Missing prefix")
        drafts = {} if f.exists() else {m: draw(tokens) for m, tokens in plan.items()}
        tasks.append(
            (f, {"source": stamp, "rank": i, "use": use, "old": files[f.name]}, drafts)
        )
    seals = {}
    with (
        ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
    ) as pool:
        for i, (key, h) in enumerate(
            (pool.map if pool else map)(solve_choices, tasks), 1
        ):
            seals[key] = h
            if i % 50 == 0:
                print(i, flush=True)
    if len(seals) != len(items):
        raise ValueError("Lost drawings")
    finish(out, part, seals)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features_path",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "beam",
        "old",
        "out",
    ):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=range(1, 4), default=1)
    run(**vars(ap.parse_args()))
