"""Render blind boundary alternatives with one frozen contour head and three readers."""

import argparse
from pathlib import Path

import torch
from action_lookup import predict
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_panel_vectors import proposals
from draw_planned_stitches import read_program
from draw_port_stream import checked
from predict_pair_readout import heads
from predict_receiver import solve
from predict_serial_plain import render
from predict_stitch_program import digest, read, record_json
from project_action_lookup import training
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load as vectors
from train_planned_stitches import load

from sewable.gen.stitch_program import compact

ARMS = ("fixed", "joint", "aligned_program")


def draw(ctx, img, actions, i):
    net, cls, vec, model, lookup = ctx
    base = render(net, img, {"status": "ok", "actions": actions}, i)
    if base["status"] != "ok":
        return {"drawing": base}
    codes = read_program(model, img, actions)
    zeros = [0] * len(codes)
    d = proposals(net, img, actions, vec, cls, base, zeros)["free"]["drawing"]
    row = {"drawing": d, "base": base}
    if d["status"] == "ok":
        _, links, preds, _, _ = predict(actions, lookup)
        if compact(links) != compact(d["geometry"]["stitches"]) or compact(
            links
        ) != compact(base["geometry"]["stitches"]):
            raise ValueError("Pairing changed")
        instructions = {"equal": zeros, "predicted": codes, "lookup": preds["backoff"]}
        row.update(codes=instructions, solutions=solve(d, instructions))
    return row


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    receiver,
    weights,
    trained,
    fit,
    decoded,
    aligned,
    prior,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    part = "first" if first else "all"
    dm, df = inputs(decoded, part, "decode_boundary_bundles")
    pm, pf = inputs(prior, "all", "decode_aligned_quotas")
    net, x, cfg = backbone(features, data, serial, plain, "val")
    vec, small = vectors(weights, cfg, plain, relations, receiver)
    model = load(trained, plain, data, cfg, x, False)["program"]
    fm = read(fit / "protocol.json")
    am = read(aligned / "protocol.json")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and not small
        and len(x) == 500
        and dm["paired"] == pm["paired"] == cfg["paired"]
        and pm["fit"] == digest(aligned / "all/done.json")
        and dm["fit"] == digest(fit / "all/done.json")
        and fm["data"] == am["training"] == digest(data / "protocol.json")
        and fm["plain"] == am["plain"] == digest(plain / "done.json")
        and read(fit / "all/done.json")["orders"]
        == read(aligned / "all/done.json")["orders"]
        == cfg["orders"]
    ):
        raise ValueError("Unmatched training features or order")
    ctx = net, heads(relations, plain, cfg), vec, model, training(data, cfg["paired"])
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "draw_planned_stitches",
                    "predict_serial_plain",
                    "predict_pair_readout",
                    "draw_panel_vectors",
                    "train_panel_vectors",
                    "train_planned_stitches",
                    "action_lookup",
                    "project_action_lookup",
                    "predict_receiver",
                    "draw_port_stream",
                    "free_pair_readout",
                )
            ),
            "weights": [
                digest(d / "done.json")
                for d in (plain, relations, receiver, weights, trained / "all")
            ],
            "decoded": digest(decoded / "protocol.json"),
            "prior": digest(prior / "all/done.json"),
            "paired": cfg["paired"],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "draw_boundary_bundles")[1]
    files = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        d = checked(decoded, df, i)
        p = checked(prior, pf, i)
        seq = {a: d["plans"][a].get("actions") for a in ARMS[:2]}
        seq["aligned_program"] = p["plans"]["aligned"].get("program", {}).get("joint")
        if pilot and i <= 120:
            row = checked(out, pilot, i)
            if row["input"] != df[name] or row["prior"] != pf[name]:
                raise ValueError("Changed pilot")
        else:
            cache = {}
            entries = {}
            owners = {}
            for a, t in seq.items():
                k = tuple(t or [])
                if k not in cache:
                    entries[a] = (
                        draw(ctx, x[i - 1 : i], t, i)
                        if t
                        else {"drawing": {"status": "no_actions"}}
                    )
                    cache[k] = a
                owners[a] = cache[k]
            row = {
                "rank": i,
                "source": stamp,
                "input": df[name],
                "prior": pf[name],
                "owners": owners,
                "entries": entries,
            }
            record_json(out / name, row)
        files[name] = digest(out / name)
        if i % 20 == 0:
            print(i, flush=True)
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in [
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "receiver",
        "weights",
        "trained",
        "fit",
        "decoded",
        "aligned",
        "prior",
        "out",
    ]:
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
