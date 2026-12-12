"""Predict unprojected lengths, sealing image-only results before any given-graph control."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import SCALE, decode_rule, draw
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_metric_edges import EdgeLengths, features, geometry, helpers, mm
from train_pair_readout import addresses, backbone, encode, inputs


def load_weights(fit, plain, cfg):
    proof = read(fit / "done.json")
    meta = read(fit / "protocol.json")
    if (
        meta["source"] != digest(plain / "done.json")
        or meta["helpers"] != helpers()
        or meta["training"] != cfg
        or proof["source"] != digest(fit / "protocol.json")
        or proof["weights"] != digest(fit / "final.pt")
        or len(proof["history"]) != len(cfg["orders"])
    ):
        raise ValueError("Wrong length model")
    net = EdgeLengths()
    net.load_state_dict(
        torch.load(fit / "final.pt", map_location="cpu", weights_only=True)
    )
    return net.eval()


def verify(drawings, paths, rules, n):
    if not len(drawings) == len(paths) == len(rules) == n:
        raise ValueError("Lost inputs")
    for i, (d, p, r) in enumerate(zip(drawings, paths, rules, strict=True), 1):
        if (
            not i == d["rank"] == r["rank"]
            or d["status"] != r["status"]
            or (d["status"] != p["status"] and d["status"] != "generation_rejected")
        ):
            raise ValueError("Mismatched design")


@torch.no_grad()
def infer(i, x, seq, expected, model, head, nets):
    h, k, v = encode(model, x, trajectory(seq)[None], torch.tensor([len(seq)]))
    kind = k[0].argmax(1)
    g, order = draw(seq, kind.tolist(), np.sinh(v[0].numpy().astype(float)) * SCALE)
    if g != expected:
        raise ValueError("Changed geometry")
    z, idx = features(seq, h[0], geometry(seq, v[0], kind))
    ids = addresses(seq)
    if not torch.equal(idx, ids[:, :2]) or ids[:, 2].tolist() != order:
        raise ValueError("Mismatched order")
    estimated = mm(head(z))
    if not torch.isfinite(estimated).all() or not (estimated > 0).all():
        raise ValueError("Nonpositive prediction")
    row = {"rank": i, "status": "ok", "lengths": estimated.tolist()}
    for name in ("program", "measured"):
        row[name] = [
            decode_rule(v) for v in nets[name](inputs(h[0], ids, False)).numpy()
        ]
    return row


def seal(out, mode, rows, meta):
    dest = out / mode
    dest.mkdir(parents=True, exist_ok=True)
    record_json(dest / "lengths.json", rows)
    record_json(
        dest / "sealed.json",
        dict(mode=mode, n=len(rows), data=digest(dest / "lengths.json"), **meta),
    )
    print(mode, len(rows), sum(len(d.get("lengths", ())) for d in rows), flush=True)


def run(
    features_dir,
    data,
    serial,
    plain,
    pred,
    relations,
    rules,
    fit,
    out,
    paired=None,
    given=None,
):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model, x, cfg = backbone(features_dir, data, serial, plain, "val")
    head = load_weights(fit, plain, cfg)
    nets = heads(relations, plain, cfg)
    saved = read(pred / "sealed.json")
    codes = read(rules / "sealed.json")
    if (
        saved["fit"] != digest(plain / "done.json")
        or saved["paired"] != cfg["paired"]
        or codes["fit"] != digest(relations / "done.json")
        or codes["source"] != digest(pred / "sealed.json")
        or codes["rules"] != digest(rules / "rules.json")
        or any(
            saved["files"][f] != digest(pred / f) for f in ("draw.json", "paths.json")
        )
    ):
        raise ValueError("Changed archive")
    meta = {
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "train_metric_edges",
                "predict_pair_readout",
                "train_pair_readout",
                "anonymous_pattern",
                "repair_training",
            )
        ),
        "fit": digest(fit / "done.json"),
        "pred": digest(pred / "sealed.json"),
        "rules": digest(rules / "sealed.json"),
    }
    drawings = read(pred / "draw.json")
    paths = model.propose(x, True)
    if paths != read(pred / "paths.json"):
        raise ValueError("Changed predictions")
    proposals = read(rules / "rules.json")
    verify(drawings, paths, proposals, len(x))
    rows = []
    for j, (d, path, r) in enumerate(zip(drawings, paths, proposals, strict=True)):
        if d["status"] != "ok":
            rows.append({"rank": j + 1, "status": d["status"]})
            continue
        item = infer(
            j + 1, x[j : j + 1], path["actions"], d["geometry"], model, head, nets
        )
        if any(item[k] != r[k] for k in ("program", "measured")):
            raise ValueError("Changed rules")
        rows.append(item)
    seal(out, "free", rows, meta)
    if given is None and paired is None:
        return
    from audit_anonymous_prefix import sources

    if paired is None or given is None or len(x) != 500:
        raise ValueError("Need full sealed archive")
    prev = read(given / "protocol.json")
    locked = read(given / "all/done.json")
    if (
        prev["models"]["plain"] != digest(plain / "done.json")
        or prev["paired"] != digest(paired / "paired.json")
        or locked["source"] != digest(given / "protocol.json")
    ):
        raise ValueError("Control mismatch")
    items = []
    for i, s in enumerate(sources(paired, data, 500), 1):
        f = given / f"case_{i:03d}.json"
        row = read(f)
        if (
            locked["files"][f.name] != digest(f)
            or row["rank"] != i
            or s["unseen"] != row["unseen"]
        ):
            raise ValueError("Changed control")
        items.append(
            infer(
                i,
                x[i - 1 : i],
                s["tokens"],
                row["drawings"]["plain"],
                model,
                head,
                nets,
            )
        )
    seal(out, "given", items, dict(given=digest(given / "all/done.json"), **meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "features_dir",
        "data",
        "serial",
        "plain",
        "pred",
        "relations",
        "rules",
        "fit",
        "out",
    ):
        p.add_argument(key, type=Path)
    p.add_argument("--paired", type=Path)
    p.add_argument("--given", type=Path)
    run(**vars(p.parse_args()))
