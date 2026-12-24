"""Transfer a sealed graph vote to neutral drawings before independent grading."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from anonymous_pattern import plan
from draw_panel_vectors import proposals
from draw_prefix_beam import render_choice
from predict_receiver import solve
from select_graph_ridge import ORDER

from experiments.structure import audit_novel_counts as old
from experiments.structure import blind_radius as neutral
from experiments.structure import draw_novel_counts as model
from experiments.structure import predict_ease_veto as ease

STUDY = "draw_graph_vote"
SPEC = Path("docs/graph-vote.md")
ARCHIVES = {
    "plans": model.ARCHIVES["plans"],
    "typed_draw": "fb6b0219a91d8e87173fff9b7ffcbcbfc4211c723ab368198d9ec2feaf0d2354",
    "typed_repeat_draw": "bd732b901d7a59c236d4de5b08722025b7607d81bbceeaa14c282fc0458e0324",
    "graph_ridge": "b224284bdcc88a37f427e7fc20e42642d1b1600899a8f13cc07ec84201244659",
    **neutral.ARCHIVES,
}
ARMS = ("joint", "first", "vote")


def vote(rows):
    if len(rows) != 9:
        raise ValueError("Incomplete bank")
    keys = list(map(tuple, rows))
    freq = Counter(keys)
    return max(range(9), key=lambda j: freq[keys[j]])


def choose(items, sig):
    plans, one, reps, choices, raw, n, dec = items
    if (
        one["input"] != sig[0]
        or reps["input"] != sig[1]
        or choices["input"] != sig[1:3]
        or raw["input"] != sig[0]
        or n["input"]["plans"] != sig[0]
        or n["input"]["draw"] != sig[4]
        or dec["input"][:2] != [sig[0], sig[4]]
    ):
        raise ValueError("Wrong image")
    chosen = vote(choices["cats"])
    if chosen != choices["which"]["plurality"] or choices["which"]["first"] != 0:
        raise ValueError("Wrong vote")
    runs = {ORDER[0][0]: one["plans"], **reps["plans"]}
    actions = [runs[s][k]["actions"] for s, k in ORDER]
    joint = plans["plans"]["joint"]["actions"]
    if one["plans"]["joint"]["actions"] != joint:
        raise ValueError("Wrong control")
    return {"joint": joint, "first": actions[0], "vote": actions[chosen]}, chosen


def predict(ctx, reader, i, t):
    net, x, cls, rec, vec, models = ctx
    img = x[i - 1 : i]
    base = render_choice(net, img, cls, rec, t, i, 1.1)["drawing"]
    rules = []
    decl = []
    d = base
    if base["status"] == "ok":
        rules = ease.readouts(net, img, t, cls, {"separate": models["separate"]})[
            "separate"
        ][0]
        pred = ease.intervals(net, img, t, cls, reader)["interval"][0]
        decl = ease.attach(rules, pred)
        d = proposals(net, img, t, vec, cls, base, rules)["free"]["drawing"]
    all_rules = {"equal": [0] * len(rules), "separate": rules}
    if d["status"] == "ok":
        if d["geometry"]["stitches"] != plan(t)[1]:
            raise ValueError("Changed prediction")
        solutions = solve(d, all_rules)
    else:
        solutions = {k: {"status": "generation_rejected"} for k in all_rules}
    return {"drawing": d, "rules": all_rules, "solutions": solutions, "decl": decl}


def shared(actions):
    seen = {}
    return {k: seen.setdefault(tuple(actions[k]), k) for k in ARMS}


def generate(ctx, reader, i, items, sig):
    actions, chosen = choose(items, sig)
    owners = shared(actions)
    entries = {}
    for k in ARMS:
        if k != owners[k] or (k == "joint" and i > 8):
            continue
        z = predict(ctx, reader, i, actions[k])
        if k == "joint":
            raw, n, dec = items[-3:]
            if (
                z["drawing"]
                != raw["drawings"][raw["owners"]["joint"]]["free"]["drawing"]
                or z["decl"] != ease.attach(dec["base"], dec["interval"])
                or any(
                    z[field][key] != n[field][key]
                    for field in ("rules", "solutions")
                    for key in z["rules"]
                )
            ):
                raise ValueError("Joint replay drift")
        else:
            entries[k] = z
    return {"actions": actions, "choice": chosen, "owners": owners, "entries": entries}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior,
    trained,
    interval,
    root,
    paired,
    published,
    full,
):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    weights = [
        old.digest(p / "done.json") for p in (plain, relations, fit, prior, trained)
    ]
    if (
        weights != old.read(root / "draw/protocol.json")["weights"]
        or old.digest(interval / "done.json") != ease.FIT
    ):
        raise ValueError("Changed weights")
    ctx = model.context(
        features, data, serial, plain, relations, fit, prior, trained, paired
    )
    reader = {
        "interval": ease.load(
            interval, old.read(plain / "protocol.json"), plain, relations
        )["interval"]
    }
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "weights": weights,
        "interval": ease.FIT,
        "paired": old.digest(paired / "paired.json"),
        "order": list(map(list, ORDER)),
        "controller": old.digest(Path(model.__file__)),
        "attachment": old.digest(Path(ease.__file__)),
        "helpers": model.signature(
            (
                "anonymous_pattern",
                "draw_panel_vectors",
                "draw_prefix_beam",
                "predict_receiver",
                "draw_signed_feed",
                "draw_interval_program",
                "select_graph_ridge",
            )
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            rows.append(
                {"rank": i, "input": sig, **generate(ctx, reader, i, items, sig)}
            )
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published)
        print("distinct new drawings", sum(len(r["entries"]) for r in rows), flush=True)
        if not full and not published:
            break


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "trained",
        "interval",
        "root",
        "paired",
    ):
        cli.add_argument(key, type=Path)
    cli.add_argument("--published", action="store_true")
    cli.add_argument("--full", action="store_true")
    run(**vars(cli.parse_args()))
