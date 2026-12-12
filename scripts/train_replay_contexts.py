"""Replace the states of aligned training operations while preserving all original labels."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from align_training_contexts import BLOCK
from consensus_contexts import aggregate, agree
from predict_anonymous import trajectory
from predict_pair_readout import heads, predict
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_anonymous import batches
from train_pair_readout import (
    addresses,
    backbone,
    encode,
    extract,
    fit,
    helpers,
    inputs,
)


def substitute(teacher, generated, pairs):
    if len({p for p, _, _ in pairs}) != len(pairs) or len(
        {t for _, t, _ in pairs}
    ) != len(pairs):
        raise ValueError("Repeated address")
    result = teacher.clone()
    for p, t, flip in pairs:
        if not (0 <= p < len(generated) and 0 <= t < len(teacher) and flip in (0, 1)):
            raise ValueError("Invalid mapping")
        result[t] = generated[p].flip(0) if flip else generated[p]
    return result


def replay(net, x, rows, samples, steps, offsets):
    counts = Counter(designs=0, matched=0, gather=0, ease=0, equal=0, swapped=0)
    for i, row in enumerate(rows):
        a, b = offsets[i : i + 2]
        teacher, _, labels = samples[i]
        if row["rank"] != i + 1:
            raise ValueError("Out of order")
        if row["status"] != "ok":
            if row["pairs"]:
                raise ValueError("Failure with pairs")
            continue
        tokens = row["actions"]
        if row["same"] != (tokens == steps[a:b, 0].tolist()):
            raise ValueError("Wrong training context")
        if row["same"] or not row["pairs"]:
            continue
        idx = addresses(tokens)
        if len(idx) != row["predicted"]:
            raise ValueError("Wrong predicted seam count")
        h, _, _ = encode(
            net, x[i : i + 1], trajectory(tokens)[None], torch.tensor([len(tokens)])
        )
        new = substitute(teacher, inputs(h[0], idx, False), row["pairs"])
        samples[i] = (new, None, labels)
        counts["designs"] += 1
        for _, t, s in row["pairs"]:
            k = int(labels[t, 0])
            counts["equal" if k == 0 else "ease" if k < 3 else "gather"] += 1
            counts["matched"] += 1
            counts["swapped"] += s
    return dict(counts)


def prepare(features, data, serial, plain, controls, alignment, small):
    net, x, cfg = backbone(features, data, serial, plain, "train")
    meta = read(data / "protocol.json")
    manifest = alignment / ("first.json" if small else "done.json")
    gate = read(manifest)
    a = read(alignment / "protocol.json")
    if (
        a["training"] != cfg
        or cfg["pilot"]
        or a["code"] != digest(Path(__file__).with_name("consensus_contexts.py"))
        or a["binding"]
        != digest(Path(__file__).with_name("align_training_contexts.py"))
        or a["data"] != digest(data / "protocol.json")
        or a["source"] != digest(plain / "done.json")
        or a["helpers"] != helpers()
        or a["block"] != BLOCK
        or a["metrics"] != digest(Path("sewable/eval/metrics.py"))
        or gate["source"] != digest(alignment / "protocol.json")
        or any(
            meta["files"][k] != digest(data / k) for k in ("shapes.npz", "program.npy")
        )
    ):
        raise ValueError("Changed training material")
    models = heads(controls, plain, cfg)
    n = BLOCK if small else len(x)
    if len(gate["files"]) != (n + BLOCK - 1) // BLOCK:
        raise ValueError("Changed block count")
    rows = []
    counts = Counter()
    for start in range(0, n, BLOCK):
        name = f"train_{start:05d}.json"
        block = read(alignment / name)
        if (
            digest(alignment / name) != gate["files"][name]
            or block["source"] != gate["source"]
            or len(block["rows"]) != min(BLOCK, n - start)
        ):
            raise ValueError("Unsealed alignment")
        counts.update(aggregate(block["rows"]))
        rows.extend(agree(r) for r in block["rows"])
    if dict(counts) != gate["counts"]:
        raise ValueError("Inconsistent alignment")
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        offsets = z["offsets"][: n + 1]
        shapes = (z["steps"][: offsets[-1]], z["values"][: offsets[-1]], offsets)
    labels = torch.from_numpy(
        np.load(data / "program.npy", allow_pickle=False)[: offsets[-1]]
    )
    samples = extract(net, x[:n], shapes, [labels])
    total = sum(len(s[0]) for s in samples)
    if not small and total != meta["stats"]["program"]["seams"]:
        raise ValueError("Wrong number of labels")
    orders = cfg["orders"]
    if small:
        orders = [
            hashlib.sha256(np.concatenate(batches(offsets, e)).tobytes()).hexdigest()
            for e in range(2)
        ]
    conf = {
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "train_pair_readout",
                "predict_pair_readout",
                "consensus_contexts",
                "align_training_contexts",
                "predict_anonymous",
            )
        ),
        "source": digest(manifest),
        "control": digest(controls / "done.json"),
        "small": small,
        "training": cfg,
        "orders": orders,
        "n": n,
        "labels": total,
    }
    return net, x, models["program"], samples, rows, shapes, counts, conf


def fit_one(folder, conf, kind, samples, offsets):
    folder.mkdir(parents=True, exist_ok=True)
    record_json(folder / "protocol.json", dict(**conf, mode=kind))
    sha = fit(folder, "program", samples, offsets, conf["orders"])
    model = torch.load(folder / "program.pt", map_location="cpu", weights_only=True)
    return model, sha


def train(features, data, serial, plain, controls, alignment, out, small):
    net, x, original, samples, rows, shapes, counts, conf = prepare(
        features, data, serial, plain, controls, alignment, small
    )
    record_json(out / "protocol.json", conf)
    control, proof = fit_one(out / "teacher", conf, "teacher", samples, shapes[-1])
    if not small and (
        set(control) != set(original.state_dict())
        or not all(torch.equal(v, original.state_dict()[k]) for k, v in control.items())
    ):
        raise ValueError("Teacher replication mismatch")
    changed = replay(net, x, rows, samples, shapes[0], shapes[-1])
    if (
        changed["matched"] != counts["used"]
        or changed["swapped"] != counts["swapped"]
        or changed["designs"] != counts["designs"]
        or sum(len(s[2]) for s in samples) != conf["labels"]
    ):
        raise ValueError("Coverage changed")
    print("substitutions", changed, flush=True)
    state, proof2 = fit_one(out / "replay", conf, "replay", samples, shapes[-1])
    if all(torch.equal(v, control[k]) for k, v in state.items()):
        raise ValueError("No change in weights")
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "teacher": proof,
            "replay": proof2,
            "counts": changed,
        },
    )
    print("fit", conf["n"], conf["labels"], flush=True)


def infer(features, data, serial, plain, controls, pred, rules, out):
    cfg = read(out / "protocol.json")
    proof = read(out / "done.json")
    net, x, base = backbone(features, data, serial, plain, "val")
    archive = read(pred / "sealed.json")
    old = read(rules / "sealed.json")
    if (
        cfg["small"]
        or cfg["training"] != base
        or proof["source"] != digest(out / "protocol.json")
        or cfg["code"] != digest(Path(__file__))
        or cfg["helpers"] != signature(cfg["helpers"])
        or cfg["control"] != digest(controls / "done.json")
        or old["fit"] != cfg["control"]
        or old["source"] != digest(pred / "sealed.json")
        or old["rules"] != digest(rules / "rules.json")
        or archive["paired"] != base["paired"]
        or archive["fit"] != digest(plain / "done.json")
        or any(
            archive["files"][k] != digest(pred / k) for k in ("paths.json", "draw.json")
        )
    ):
        raise ValueError("Wrong archive for inference")
    models = {}
    from train_pair_readout import Relation

    for k in ("teacher", "replay"):
        folder = out / k
        ck = read(folder / "program.json")
        if (
            digest(folder / "program.json") != proof[k]
            or digest(folder / "program.pt") != ck["weights"]
            or read(folder / "protocol.json") != dict(**cfg, mode=k)
            or ck["source"] != digest(folder / "protocol.json")
        ):
            raise ValueError("Wrong fit")
        model = Relation()
        model.load_state_dict(
            torch.load(folder / "program.pt", map_location="cpu", weights_only=True)
        )
        models[k] = model.eval()
    ds = read(pred / "draw.json")
    ps = read(pred / "paths.json")
    prev = read(rules / "rules.json")
    if not len(ds) == len(ps) == len(prev) == len(x) == 500:
        raise ValueError("Wrong development set")
    items = []
    for i, (d, path, r) in enumerate(zip(ds, ps, prev, strict=True)):
        row = predict(net, models, x[i : i + 1], path, d, i + 1)
        if (
            row["rank"] != r["rank"]
            or row["status"] != r["status"]
            or row.get("teacher") != r.get("program")
        ):
            raise ValueError("Different teacher prediction")
        items.append(row)
    record_json(out / "rules.json", items)
    record_json(
        out / "sealed.json",
        {
            "source": digest(out / "done.json"),
            "control": digest(rules / "sealed.json"),
            "rules": digest(out / "rules.json"),
        },
    )
    print("sealed", len(items), flush=True)


def run(
    features,
    data,
    serial,
    plain,
    controls,
    alignment,
    out,
    small,
    pred=None,
    rules=None,
):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if small != (pred is None) or small != (rules is None):
        raise ValueError("Only full runs receive development predictions")
    out.mkdir(exist_ok=True, parents=True)
    if not (out / "done.json").exists():
        train(features, data, serial, plain, controls, alignment, out, small)
    if not small:
        infer(features, data, serial, plain, controls, pred, rules, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "controls", "alignment", "out"):
        ap.add_argument(k, type=Path)
    for k in ("pred", "rules"):
        ap.add_argument("--" + k, type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
