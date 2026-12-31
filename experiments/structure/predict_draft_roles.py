"""Blind role correction on the frozen image generator's own panel graph and raw coordinates."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read
from prepare_anonymous import measured
from read_bundle_roles import emit, named_keys
from seam_fragments import signature

from experiments.structure import fit_draft_roles as fit
from experiments.structure import rank_mask_energy as rank

src = fit.src
archive = src.archive
store = src.store
STUDY = "draft_role_choice"
TRAIN = "d67ae20dff28565d5eac39e3bdce3b2818f1f32f4c1e2f3091dc0bc79c1afdb5"
HEIGHT = archive.exe.FIT
ARMS = ("height", "length", *fit.ARMS, *("fused_" + q for q in fit.ARMS))


def positions(s, p):
    masks = {}
    opts = {}
    address = {}
    for key, vocab, pick, j in zip(
        s.keys, s.vocab, p["picks"], s.offsets[:-1], strict=True
    ):
        if pick:
            (masks if len(key) == 1 else opts)[key] = vocab[pick]
            address[key] = int(j + pick)
    tags = named_keys(masks, opts, p["stitches"])
    grouped = defaultdict(dict)
    for h, (a, b, w, i, j) in enumerate(tags):
        t = next(t for t, e in enumerate(w) if e[:2] == (i, j))
        grouped[address[a, b]][t] = h
    result = {key: [rows[t] for t in range(len(rows))] for key, rows in grouped.items()}
    if sorted(j for ids in result.values() for j in ids) != list(range(len(tags))):
        raise ValueError("Lost operation")
    return result


def reweight(raw, bank, loc, logp):
    starts = np.cumsum([0] + [max(1, len(entries)) for entries in bank])
    logits = raw.astype(float).copy()
    for key, ids in loc.items():
        for t, (c, _, _) in enumerate(bank[key]):
            if len(c) != len(ids):
                raise ValueError("Bundle mismatch")
            logits[starts[key] + t] += logp[ids, c].mean()
    return logits


def direct(logits, amount):
    chosen = logits.argmax(1).tolist()
    return [
        emit((c - 2 if c > 4 else c, float(amount[j, c])), 0)
        for j, c in enumerate(chosen)
    ]


def predict(items, sig, s, bank, nets, raw):
    plan, d = archive.source(items, sig)
    if d is None or d["drawing"]["status"] != "ok":
        return {"failure": "unavailable"}
    geometry = d["drawing"]["geometry"]
    x, adj, _ = src.drawing(geometry)
    loc = positions(s, plan)
    if rank.dec.attach(s, plan, bank, raw)["operations"] != plan["operations"]:
        raise ValueError("Changed baseline")
    commands = {
        "height": plan["operations"],
        "length": [emit((c, z), 0) for c, z, _ in measured(geometry)],
    }
    for k, (net, mean, std) in nets.items():
        inputs = torch.from_numpy(((x - mean) / std).clip(-5.0, 5.0))
        z, r = net(inputs, torch.from_numpy(adj))
        if not torch.isfinite(z).all() or not torch.isfinite(r).all():
            raise ValueError("Nonfinite command")
        commands[k] = direct(z, r)
        new = reweight(raw, bank, loc, z.log_softmax(1).numpy())
        commands["fused_" + k] = rank.dec.attach(s, plan, bank, new)["operations"]
    if any(len(c) != len(plan["stitches"]) for c in commands.values()):
        raise ValueError("Changed count")
    return {"commands": commands}


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.private(root)
    folder = root / fit.STUDY / "all"
    m, scores, h = archive.exe.spatial.load_bank(
        root, features, data, serial, plain, tower, cells, HEIGHT
    )
    rec = read(folder / "done.json")
    meta = read(folder / "protocol.json")
    if not (
        digest(folder / "done.json") == TRAIN
        and rec["source"] == digest(folder / "protocol.json")
        and meta["code"] == digest(Path(fit.__file__))
        and meta["spec"] == digest(src.SPEC)
        and meta["arrays"] == digest(root / src.STUDY / "all.json")
        and h
        == digest(paired / "paired.json")
        == read(root / src.STUDY / "protocol.json")["paired"]
    ):
        raise ValueError("Wrong training")
    nets = {k: fit.restore(folder, k, rec) for k in fit.ARMS}
    s = rank.decoder(m)
    tag = {
        "code": digest(Path(__file__)),
        "spec": meta["spec"],
        "fit": TRAIN,
        "height": HEIGHT,
        "archives": archive.INPUTS,
        "paired": h,
        "modules": [
            digest(Path(v.__file__))
            for v in (src, archive, store, fit, rank, archive.exe.spatial)
        ],
        "helpers": signature(
            (
                "read_bundle_roles",
                "prepare_anonymous",
                "probe_mate_length",
                "plan_typed_links",
                "decode_regional_programs",
                "train_reachable_vertex",
                "anonymous_pattern",
            )
        ),
    }

    def process(i, items, sig):
        return predict(items, sig, s, m["bank"], nets, scores["height"][0][i - 1])

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in archive.exe.spatial.fit.ARGS:
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
