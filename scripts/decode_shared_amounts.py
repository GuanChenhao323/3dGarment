"""Decode a ratio variable from the acceptable mass at every referring instruction."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np
import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_amount_text import directed
from draw_port_stream import checked
from intervene_contact_amount import pattern
from learn_gather_bindings import compile_plan, resolve
from predict_pair_readout import heads
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_pair_readout import backbone
from train_signed_feed import HIGH, LOW, K, decode, load

GRID = np.array(
    [min(3.0, max(1.1, 1 / (1 - LOW - i * (HIGH - LOW) / (K - 1)))) for i in range(K)]
)
METHODS = ("original", "median", "single", "joint", "sum", "shuffle")


def masses(prob, R, grid=GRID):
    if (
        prob.shape != (len(R), len(grid))
        or not np.isfinite(R).all()
        or np.any(R <= 0)
        or not np.allclose(prob.sum(1), 1, rtol=0, atol=1e-9)
        or np.any(prob < 0)
    ):
        raise ValueError("Invalid law or receiver")
    accept = (
        np.abs(grid[:, None] - grid[None, :])[None, :, :]
        * R[:, None, None]
        / grid[None, None, :]
        <= 3
    )
    return (accept @ prob[..., None]).squeeze(-1)


def choose(mass, previous, logarithm=True, grid=GRID):
    scores = (np.log(np.maximum(mass, 1e-12)) if logarithm else mass).sum(0)
    mode = median(previous)
    candidates = np.flatnonzero(scores >= scores.max() - 1e-12)
    return float(min(grid[candidates], key=lambda v: (abs(v - mode), v)))


def decide(codes, plan, prob, R, rank):
    ids = [i for i, t in enumerate(codes) if t]
    slots = [plan["slots"][i][2] for i in ids]
    if compile_plan(codes, slots) != plan:
        raise ValueError("Different binding")
    shuffled = np.random.default_rng(1212 + rank).permutation(slots).tolist()
    q = masses(prob, R)
    result = {"original": compile_plan(codes, list(range(len(ids)))), "median": plan}
    for name, labels in [
        ("single", list(range(len(ids)))),
        ("joint", slots),
        ("sum", slots),
        ("shuffle", shuffled),
    ]:
        p = compile_plan(codes, labels)
        for k in range(len(p["values"])):
            z = [j for j, i in enumerate(ids) if p["slots"][i][2] == k]
            p["values"][k] = choose(q[z], [codes[ids[j]][2] for j in z], name != "sum")
        result[name] = p
    for p in result.values():
        if any(
            (a and a[:2]) != (b and b[:2])
            for a, b in zip(codes, resolve(p), strict=True)
        ):
            raise ValueError("Role drift")
    return result


@torch.no_grad()
def generate(row, b, ctx):
    e = row["entry"]
    if e["status"] != "ok":
        if b["plans"]:
            raise ValueError("Unexpected plan")
        return {}
    net, x, cls, reader = ctx
    i = row["rank"]
    seq = row["beam"][row["pick"]]["actions"]
    out = reader(directed(net, x[i - 1 : i], seq, cls))
    codes = e["rules"]["learned"]
    if decode(out)[0] != codes or resolve(b["plans"]["independent"]) != codes:
        raise ValueError("Baseline drift")
    free = e["drafts"]["free"]
    p = pattern(free)
    prob = out[1].double().softmax(2).numpy()
    R = []
    laws = []
    for j, (s, t) in enumerate(zip(free["geometry"]["stitches"], codes, strict=True)):
        if t:
            if t[0] != "gather":
                raise ValueError("Unexpected role")
            R.append(p.edge(tuple(s[1 - t[1]])).length())
            laws.append(prob[j, t[1]])
    return decide(
        codes, b["plans"]["strict"], np.asarray(laws).reshape(-1, K), np.asarray(R), i
    )


def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    weights,
    models,
    draw,
    bound,
    out,
    first,
):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    ctx = (
        net,
        x,
        heads(relations, plain, cfg),
        load(models, cfg, plain, relations)["separate"],
    )
    dm, df = inputs(draw, "all", "draw_role_amount")
    bm, bf = inputs(bound, "all", "bind_generated_gathers")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and not cfg["pilot"]
        and cfg["paired"] == dm["paired"]
        and bm["draw"] == digest(draw / "all/done.json")
        and dm["weights"]
        == [digest(z / "done.json") for z in (plain, relations, fit, weights, models)]
    ):
        raise ValueError("Unpaired weights")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "bind_generated_gathers",
                    "learn_gather_bindings",
                    "draw_amount_text",
                    "draw_port_stream",
                    "train_signed_feed",
                    "train_pair_readout",
                    "intervene_contact_amount",
                    "predict_pair_readout",
                )
            ),
            "draw": bm["draw"],
            "bound": digest(bound / "all/done.json"),
            "weights": dm["weights"],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "decode_shared_amounts")[1]
    files = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        if pilot and i <= 120:
            checked(out, pilot, i)
        else:
            row, b = checked(draw, df, i), checked(bound, bf, i)
            if b["input"] != df[name]:
                raise ValueError("Wrong case")
            record_json(
                out / name,
                {
                    "rank": i,
                    "source": stamp,
                    "input": df[name],
                    "plans": generate(row, b, ctx),
                },
            )
        files[name] = digest(out / name)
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
        "weights",
        "models",
        "draw",
        "bound",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
