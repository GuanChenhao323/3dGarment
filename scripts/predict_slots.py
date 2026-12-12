"""Image-only decoding and independent relation readout at the selected seam endpoints."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import LIMIT, SCALE, decode_rule, name, shape
from edge_program import meta
from mate_image_features import load
from panel_slots import ARMS, layouts, match
from predict_stitch_program import digest, read, record_json
from score_stitch_program import ERRORS, parse_output
from slot_net import SlotNet
from summarize_visual_mates import write
from train_slots import sources

from sewable.gen.stitch_program import compact


def models(features, data, fit):
    cfg = read(fit / "protocol.json")
    if sources(data, features) != {k: v for k, v in cfg.items() if k != "images"}:
        raise ValueError("Unverified fit")
    x = torch.from_numpy(load(features, "val", cfg["pilot"]))
    nets = {}
    images = None
    orders = None
    proofs = {}
    for a in ARMS:
        root = fit / a
        ck = root / "final.pt"
        proof = read(root / "done.json")
        if (
            proof["weights"] != digest(ck)
            or proof["arm"] != a
            or proof["source"] != digest(fit / "protocol.json")
            or len(proof["orders"]) != cfg["epochs"]
        ):
            raise ValueError("Wrong weights")
        st = torch.load(ck, map_location="cpu", weights_only=True)
        v = ((x - st["mean"]) / st["std"]).clamp(-5, 5)
        if images is None:
            images, orders = v, proof["orders"]
        if not torch.equal(v, images) or proof["orders"] != orders:
            raise ValueError("Unpaired models")
        net = SlotNet(x.shape[1])
        net.load_state_dict(st["net"])
        nets[a] = net.eval()
        proofs[a] = digest(root / "done.json")
    return nets, images, proofs


def combine(a, b):
    return decode_rule(((a + b[[0, 2, 1, 4, 3, 5, 7, 6, 9, 8]]) * 0.5).tolist())


def assemble(sizes, pairs, flips, drawing):
    # Edge-centred coordinates are in the same training frame as the serial model.
    x = np.sinh(drawing[:, 4:].astype(float)) * SCALE
    if not np.isfinite(x).all():
        raise ValueError("Non-finite coordinates")
    kind = drawing[:, :4].argmax(1)
    panels = []
    ids = []
    names = [name(i) for i in range(len(sizes))]
    for i, n in enumerate(sizes):
        start = len(ids)
        end = start + n
        c = x[start:end]
        panels.append(
            {
                "name": names[i],
                "verts": (c[:, :2] + c[:, 6:8].mean(0)).tolist(),
                "edges": [shape(kind[j], x[j]) for j in range(start, end)],
                "place": c[:, 8:].mean(0).tolist(),
            }
        )
        ids.extend([[names[i], j] for j in range(n)])
    if len(ids) != len(x) or sorted(pairs) != pairs or any(i >= j for i, j in pairs):
        raise ValueError("Changed stitch order")
    stitches = [[ids[i], ids[j], f] for (i, j), f in zip(pairs, flips, strict=True)]
    return {"meta": meta(names, stitches), "panels": panels, "stitches": stitches}


def query(net, z, arm, sizes, bind=None):
    positions = torch.from_numpy(layouts(sizes))[None]
    mask = torch.ones(positions.shape[:2], dtype=torch.bool)
    return net(
        z,
        torch.tensor([len(sizes)]),
        torch.tensor([sizes]),
        positions,
        mask,
        arm != "plain",
        bind,
    )


def sizes_of(net, z):
    n = net.count(z).argmax(1) + 1
    _, out = net.panels(z, n, int(n.item()))
    return (out[0].argmax(1) + 3).tolist()


def pairings(net, z, arm, sizes):
    _, scores, _, _, drawing = query(net, z, arm, sizes)
    pairs = match(scores[0].numpy())
    bind = torch.arange(sum(sizes))[None]
    for i, j in pairs:
        bind[0, i] = j
        bind[0, j] = i
    _, _, flip, _, check = query(net, z, arm, sizes, bind)
    if not torch.equal(drawing, check):
        raise ValueError("Binding changed geometry")
    flips = [int((flip[0, i] + flip[0, j]).argmax().item()) for i, j in pairs]
    return pairs, flips, drawing[0].numpy(), bind


@torch.no_grad()
def predict(nets, x, arm, i):
    z = {a: net.encoder(x) for a, net in nets.items()}
    sizes = sizes_of(nets[arm], z[arm])
    src = {"rank": i, "sizes": sizes, "status": "limit"}
    if sum(sizes) + len(sizes) > LIMIT:
        return src, {"rank": i, "status": src["status"]}
    pairs, flips, drawing, bind = pairings(nets[arm], z[arm], arm, sizes)
    src.update(
        status="generation_rejected",
        pairs=[[*k, f] for k, f in zip(pairs, flips, strict=True)],
    )
    if not pairs:
        return src, {"rank": i, "status": src["status"]}
    g = assemble(sizes, pairs, flips, drawing)
    src["geometry"] = g
    try:
        parse_output(compact(g), "geometry")
    except ERRORS as exc:
        src["reason"] = str(exc)
    else:
        src["status"] = "ok"
    rules = {"rank": i, "status": src["status"]}
    for a in ("geometry", "program"):
        raw = query(nets[a], z[a], a, sizes, bind)[3][0].numpy()
        rules["visual_" + a] = [combine(raw[j], raw[k]) for j, k in pairs]
    return src, rules


def run(features, data, fit, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    nets, x, proofs = models(features, data, fit)
    cfg = read(fit / "protocol.json")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "paired": cfg["paired"],
            "pilot": cfg["pilot"],
            "source": digest(fit / "protocol.json"),
            "training": proofs,
            "helpers": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "score_stitch_program",
                    "slot_net",
                    "panel_slots",
                    "edge_program",
                    "anonymous_pattern",
                )
            },
        },
    )
    hashes = {}
    summary = []
    for a in ARMS:
        rows = []
        base = out / a
        base.mkdir(exist_ok=True)
        for i in range(len(x)):
            path = base / f"case_{i+1:03d}.json"
            if not path.exists():
                drawing, rules = predict(nets, x[i : i + 1], a, i + 1)
                record_json(path, {"draw": drawing, "rules": rules})
            pair = read(path)
            if (
                pair["draw"]["rank"] != i + 1
                or pair["rules"]["rank"] != i + 1
                or pair["draw"]["status"] != pair["rules"]["status"]
            ):
                raise ValueError("Unpaired")
            rows.append(pair["draw"])
            hashes[str(path.relative_to(out))] = digest(path)
            if (i + 1) % 50 == 0:
                print(a, i + 1, flush=True)
        counts = Counter(r["status"] for r in rows)
        summary.append(
            {
                "arm": a,
                "n": len(x),
                **{k: counts[k] for k in ("ok", "limit", "generation_rejected")},
                "empty": sum(r.get("pairs") == [] for r in rows),
            }
        )
        print(summary[-1], flush=True)
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "files": hashes}
    )
    if not (out / "summary.csv").exists():
        write(out / "summary.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "fit", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
