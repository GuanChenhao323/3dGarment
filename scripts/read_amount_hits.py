"""Seal donor-specific readouts from identical law weights and independent hit heads."""

import argparse
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_amount_hits import ARMS, amount_inputs
from draw_amount_text import directed
from draw_contact_continuations import SIZE
from draw_port_stream import checked
from intervene_contact_amount import pattern
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_amount_hits import GRID, MODES, K, Readout, paths
from train_image_amount import blocks, images, standard
from train_pair_readout import backbone


def decisions(logits, length, mode):
    if (
        len(logits) != len(length)
        or not torch.isfinite(length).all()
        or (length <= 0).any()
    ):
        raise ValueError("Bad donor lengths")
    hit = mode.endswith("_hit")
    choices = {}
    if hit:
        success = logits.double().sigmoid()
        choices["hit"] = logits.argmax(1)
    else:
        prob = logits.double().softmax(1)
        distance = (GRID[:, None] - GRID[None, :]).abs()
        mask = length.double()[:, None, None] * distance <= 3
        success = (mask * prob[:, None, :]).sum(2).clamp(0, 1)
        choices["law"] = (prob.cumsum(1) < 0.5).sum(1).clamp_max(K - 1)
        choices["mode"] = logits.argmax(1)
        choices["window"] = success.argmax(1)
    return {
        name: [(int(k), float(success[j, k])) for j, k in enumerate(indices.tolist())]
        for name, indices in choices.items()
    }


def ratio(k):
    return max(1.1, min(3.0, 1 / (1 - float(GRID[k]))))


def predict(ctx, d, u):
    e = d["entry"]
    if e["status"] != u["status"]:
        raise ValueError("Different plan")
    if e["status"] != "ok":
        return []
    net, x, cls, nets, w, norm = ctx
    i = d["rank"]
    codes = e["rules"]["learned"]
    ids = [(j, z[1]) for j, z in enumerate(codes) if z]
    if not ids:
        return []
    f = e["drafts"]["free"]
    p = pattern(f)
    length = torch.tensor(
        [p.edge(tuple(f["geometry"]["stitches"][j][side])).length() for j, side in ids],
        dtype=torch.double,
    )
    t = d["beam"][d["pick"]]["actions"]
    features = directed(net, x[i - 1 : i], t, cls)
    a = torch.stack([features[j, k] for j, k in ids])
    result = [{"stitch": j, "side": k, "choices": {}} for j, k in ids]
    for m in ARMS[1:]:
        model = m.replace("shift", "cells")
        logits = nets[model](a, amount_inputs(m, a, i - 1 - SIZE, w, norm))
        selected = decisions(logits, length, model)
        owner = u["owners"][m]
        blind = codes if owner == "learned" else u["entries"][owner]["codes"]
        for j, row in enumerate(result):
            for policy, vals in selected.items():
                k, conf = vals[j]
                key = m.split("_")[0] + "_" + policy
                row["choices"][key] = [ratio(k), conf]
                if key == m and abs(blind[row["stitch"]][2] - ratio(k)) > 1e-8:
                    raise ValueError("Changed original readout")
    return result


@torch.no_grad()
def run(
    features, data, serial, plain, relations, cells, models, draw, pred, out, first
):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    roots = draw, pred
    src = [read(v / "all/done.json") for v in roots]
    hashes = [digest(v / "all/done.json") for v in roots]
    render = blocks(features, cells, "val", cfg["paired"])
    w = torch.from_numpy(images(cells, "val", False))[SIZE:]
    root = models / "all"
    proof = read(root / "done.json")
    prior = read(pred / "protocol.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or cfg["pilot"]
        or prior["renders"] != render
        or prior["source"] != hashes[0]
        or prior["models"] != digest(root / "done.json")
        or proof["stats"] != digest(root / "stats.pt")
        or read(root / "protocol.json")
        != paths(features, plain, relations, cells, cfg["paired"])
        or proof["source"] != digest(root / "protocol.json")
    ):
        raise ValueError("Study drift")
    for r, s in zip(roots, src, strict=True):
        meta = read(r / "protocol.json")
        if meta["helpers"] != signature(meta["helpers"]) or s["source"] != digest(
            r / "protocol.json"
        ):
            raise ValueError("Stale drawings")
    nets = {}
    for m in MODES:
        path = root / (m + ".pt")
        if (
            proof["models"][m]["weights"] != digest(path)
            or len(proof["models"][m]["history"]) != 18
        ):
            raise ValueError("Unfinished training")
        layer = Readout()
        layer.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        nets[m] = layer.eval()
    norm = torch.load(root / "stats.pt", map_location="cpu", weights_only=True)
    ctx = net, x, heads(relations, plain, cfg), nets, standard(w, norm["cells"]), norm
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes,
            "helpers": signature(
                (
                    "draw_amount_hits",
                    "train_amount_hits",
                    "draw_amount_text",
                    "train_image_amount",
                    "intervene_contact_amount",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Changed pilot")
    files = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        d, u = [checked(v, s["files"], i) for v, s in zip(roots, src, strict=True)]
        inputs = [s["files"][name] for s in src]
        if u["input"] != inputs[0]:
            raise ValueError("Different source")
        if not first and i <= 120:
            if checked(out, pilot["files"], i)["inputs"] != inputs:
                raise ValueError("Pilot drift")
        else:
            record_json(
                out / name,
                {
                    "rank": i,
                    "source": stamp,
                    "inputs": inputs,
                    "items": predict(ctx, d, u),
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
        "cells",
        "models",
        "draw",
        "pred",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
