"""Generate a base plan and three Whole alternatives on training images held out of Height."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from experiments.structure import fit_heldout_height as fit
from sewable.gen.stitch_program import compact

pred = fit.transitions
dec = pred.dec
STUDY = "heldout_layouts"


def search(m):
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in choices]
        for k, choices in zip(keys, m["vocab"], strict=True)
    ]
    return dec.Search(keys, vocab)


def batch(root, first):
    model = root / fit.STUDY
    folder = model / ("first" if first else "all")
    data = read(folder / "done.json")
    cfg = read(model / "protocol.json")
    if not (
        cfg["spec"] == digest(fit.SPEC)
        and cfg["code"] == digest(Path(fit.__file__))
        and data["source"] == digest(model / "protocol.json")
        and cfg["methods"][1] == digest(Path(pred.__file__))
        and data["metadata"] == digest(folder / "metadata.json")
        and data["weights"] == digest(folder / "height.pt")
    ):
        raise ValueError("Different model")
    m = read(folder / "metadata.json")
    z = []
    for k in ("raw", "pooled"):
        f = folder / (k + ".npy")
        if digest(f) != data["predictions"][k]:
            raise ValueError("Logits changed")
        v = np.load(f, allow_pickle=False)
        if len(v) != m["end"] - m["n"] or not np.isfinite(v).all():
            raise ValueError("Wrong suffix")
        z.append(v)
    if (m["n"], m["end"]) != ((128, 136) if first else (8000, 10000)):
        raise ValueError("Split changed")
    return m, search(m), *z, digest(folder / "done.json")


def study(root, first, replay):
    fit.reg.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m, s, raw, z, model = batch(root, first)
    out = root / STUDY
    path = out / ("first" if first else "all")
    path.mkdir(parents=True, exist_ok=True)
    tag = {
        "code": digest(Path(__file__)),
        "inputs": digest(root / fit.STUDY / "protocol.json"),
        "modules": [digest(Path(v.__file__)) for v in (pred, fit, dec)],
        "helpers": signature(
            (
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "plan_typed_links",
                "boundary_bundles",
                "anonymous_pattern",
            )
        ),
    }
    record_json(out / "protocol.json", tag)
    source = digest(out / "protocol.json")
    if not first and read(out / "first/done.json")["source"] != source:
        raise ValueError("Missing pilot")
    lookup = {
        (int(g), int(c)): j
        for j, (g, c) in enumerate(zip(s.groups, s.classes, strict=True))
    }
    actions = {k: [] for k in pred.ARMS}
    actions["whole"] = [tuple(map(tuple, a)) for a in m["actions"]]
    receipts = {}
    for i, (r, t) in enumerate(zip(raw, z, strict=True), 1):
        p = path / f"case_{i:04d}.json"
        head = {"source": source, "model": model, "rank": m["n"] + i}
        if replay or not p.exists():
            v = dec.attach(s, s.decode(t)["joint"], m["bank"], r)
            menu = (
                pred.generate(s, m["bank"], v, r, t.astype(float), actions, lookup)
                if "actions" in v
                else None
            )
            row = json.loads(compact({**head, "height": v, "menu": menu}))
            if replay:
                if read(p) != row:
                    raise ValueError("Replay drift")
            else:
                fit.save(p, lambda f, row=row: f.write(compact(row).encode()))
        else:
            row = read(p)
            if any(row[k] != a for k, a in head.items()):
                raise ValueError("Restart drift")
        receipts[p.name] = digest(p)
        if i % 100 == 0:
            print(i, flush=True)
    record_json(
        path / "done.json", {"source": source, "model": model, "files": receipts}
    )
    print(STUDY, m["n"], digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for k in ("first", "replay"):
        p.add_argument("--" + k, action="store_true")
    study(**vars(p.parse_args()))
