"""Repeat the frozen Combined decoder with two other image planners on the unseen ranks."""

import argparse
from pathlib import Path

import torch
from draw_assignment_prior import (
    FIT,
    backbone,
    catalog,
    checked,
    config,
    control,
    digest,
    drawing,
    heads,
    inputs,
    private,
    receivers,
    reload_heads,
    signature,
    smooth,
    train,
)
from local_choices import FROZEN
from predict_stitch_program import read, record_json
from trace_command_transfer import SOURCES

SEEDS = ("1214", "1215")
PLAN = Path("docs/assignment-repeat.md")


def collect(root):
    name, script, h = SOURCES[3]
    _, idx = inputs(root / name, "all", script)
    if digest(root / name / "all/done.json") != h:
        raise ValueError("Split")
    ranks = [i for i in range(1, 501) if checked(root / name, idx, i)["unseen"]]
    if len(ranks) != 111:
        raise ValueError("Cohort")
    return ranks


def generate(ctx, alt, i, tables, p, d):
    result = {}
    for s in SEEDS:
        v = p["plans"][s]["typed"]
        rules = {
            k: d["entries"][d["runs"][s][k]]["rules"]
            for k in ("original", "mode", "equal")
        }
        j = d["entries"][d["runs"][s]["original"]]["draft"]
        if (
            rules["original"] != v["operations"]
            or rules["mode"] != v["mode"]
            or any(rules["equal"])
            or d["drawings"][j] != drawing(ctx, i, v)
        ):
            raise ValueError("Replay")
        adaptive = drawing(alt, i, v)
        combined = smooth(adaptive, v["operations"], tables, False)
        result[s] = {"drawing": combined, "rules": rules}
    return result


def archive(out, stamp, schedule, one, first, replay):
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    h = digest(out / "protocol.json")
    old = {} if first else read(out / "first.json")["files"]
    files = {}
    for rank, i in enumerate(schedule[:8] if first else schedule, 1):
        f = out / f"case_{i:03d}.json"
        if not f.exists() or replay:
            record_json(f, {"rank": i, "source": h, **one(i)})
        files[f.name] = digest(f)
        checked(out, files, i)
        if f.name in old and files[f.name] != old[f.name]:
            raise ValueError("Pilot drift")
        if rank % 25 == 0:
            print(rank, flush=True)
    receipt = out / ("first.json" if first else "all.json")
    record_json(receipt, {"source": h, "files": files})
    print(len(files), digest(receipt))


@torch.no_grad()
def run(
    features, data, serial, plain, relations, fit, prior, paired, root, first, replay
):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = control(prior, cfg, plain, relations, fit)
    ctx = net, x, heads(relations, plain, cfg), recv["independent"], vec
    adaptive = reload_heads(root, "full", cfg, prior)["adaptive"]
    alt = (*ctx[:-1], {**vec, "free": adaptive})

    folder, script, h = SOURCES[2]
    m, idx = inputs(root / folder, "all", script)
    src = root / "typed_repeat_draw"
    a, ai = inputs(src, "all", "repeat_typed_draw")
    if not (
        not short
        and not small
        and digest(root / "orbit_fit/full/done.json") == FIT
        and m["weights"]
        == [digest(p / "done.json") for p in (plain, relations, fit, prior)]
        and m["paired"] == a["paired"] == cfg["paired"] == config(paired)["paired"]
        and digest(root / folder / "all/done.json") == h
        and digest(src / "all/done.json") == FROZEN[1]
    ):
        raise ValueError("Source")
    schedule = collect(root)
    tables = catalog(train(paired))
    stamp = {
        "code": digest(Path(__file__)),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "draw_assignment_prior",
                    "train_orbit_margin",
                    "local_shape_prior",
                    "draw_forest_programs",
                    "draw_port_stream",
                    "compare_vertex_transfer",
                    "predict_pair_readout",
                    "panel_role_projection",
                )
            ),
        },
        "plan": digest(PLAN),
        "paired": cfg["paired"],
        "sources": [h, FROZEN[1], FIT, SOURCES[3][2]],
        "schedule": schedule,
    }

    def one(i):
        n = f"case_{i:03d}.json"
        return {
            "input": [ai[n], idx[n]],
            "runs": generate(
                ctx, alt, i, tables, checked(src, ai, i), checked(root / folder, idx, i)
            ),
        }

    archive(root / "assignment_repeat", stamp, schedule, one, first, replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "paired",
        "root",
    ):
        p.add_argument(k, type=Path)
    for k in ("first", "replay"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
