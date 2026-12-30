"""Draw continuous shape variants from a sealed, self-generated sewing plan."""

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from predict_stitch_program import digest, read, record_json
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature

from experiments.structure import draw_boundary_geometry as original
from experiments.structure import operation_contours as shape
from experiments.structure import predict_contact_votes as image
from experiments.structure import train_degree_forest as fit
from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

check = shape.check
store = original.store
SPEC = Path("docs/operation-contours.md")
STUDY = "operation_contours"
BASE = "c9ef49ca4d9d9843587039430f9128fdea83f981bd6e675f2099159a2cdd7c03"
VOTES = "fb13c2f04de1fc8ee2ec98c278cad1e6afe62bc024f031122b77e946f9ada67c"
ARMS = ("image", "operation", "mode", "displaced")


def bank(data, n):
    cfg = read(data / "paired.json")
    path = data / "program.train.jsonl"
    check(digest(path) == cfg["train"]["program"]["sha256"])
    src = records(data / "geometry.train.jsonl")
    items = defaultdict(list)
    names = set()
    h = hashlib.sha256()
    for i, row in enumerate(islice(records(path), n)):
        r = next(src)
        check(
            row["split"] == r["split"] == "train" and row["design_id"] == r["design_id"]
        )
        names.add(row["design_id"])
        obj = json.loads(target_of(row))
        codes = obj.pop("relations")
        words = shape.labels(obj, codes)
        check(obj == json.loads(target_of(r)))
        for p in obj["panels"]:
            v = np.asarray(p["verts"], float)
            k = p["name"]
            check(v.shape == (len(words[k]), 2))
            z = shape.centered(v)
            items[shape.key(k, words[k])].append((i, words[k], z))
            h.update(compact([i, k, words[k]]).encode())
            h.update(z.tobytes())
    check(len(names) == n)
    result = {
        k: tuple(np.array(col) for col in zip(*v, strict=True))
        for k, v in items.items()
    }
    return result, {
        "n": n,
        "panels": sum(map(len, items.values())),
        "keys": len(items),
        "hash": h.hexdigest(),
    }


def rankings(features, data, serial, plain, paired, root, tower, cells):
    cfg = read(root / image.STUDY / "protocol.json")
    check(
        cfg["code"] == digest(Path(image.__file__))
        and cfg["paired"] == digest(paired / "paired.json")
    )
    store.old.bind(root / image.STUDY, VOTES)
    _, _, state = fit.reg.backbone(features, data, serial, plain, "train")
    check(state["paired"] == cfg["paired"])
    x, s = fit.reg.visual(features, tower, cells, "train", 10000)
    for k, v in s.items():
        check(
            np.array_equal(
                v, np.load(root / "regional_fit/all" / (k + ".npy"), allow_pickle=False)
            )
        )
    y, _ = fit.reg.visual(features, tower, cells, "val", 500, s)
    ids = image.nearest(x, y, 10000)
    check(hashlib.sha256(ids[:, :16].tobytes()).hexdigest() == cfg["hashes"][1])
    return np.argsort(ids, axis=1)


def draw(current, bank, orders, j):
    d = current["drawing"]
    check(d["status"] == "ok")
    obj = d["geometry"]
    primary, mode = (
        shape.labels(obj, current["rules"][k]) for k in ("aligned", "mode")
    )
    rows = {k: [] for k in ARMS}
    stats = []
    for p in obj["panels"]:
        name = p["name"]
        w = primary[name]
        key = shape.key(name, w)
        check(key == shape.key(name, mode[name]))
        base = np.asarray(p["verts"], float)
        t = {}
        u = {}
        for k in ARMS:
            order = orders[(j + 250) % 500] if k == "displaced" else orders[j]
            word = None if k == "image" else (mode[name] if k == "mode" else w)
            x, ids = shape.estimate(bank.get(key), order, word, base)
            u[k] = x, ids
            rows[k].append({**p, "verts": x.tolist()})
            t[k] = round(1e3 * float(abs(x - base).sum(1).max()))
        check(u["image"][1] == u["operation"][1] == u["mode"][1])
        stats.append(
            {
                "near": u["image"][1],
                "shift": u["displaced"][1],
                "different": int(mode[name] != w),
                "image": int(np.max(abs(u["operation"][0] - u["image"][0])) > 1e-6),
                "mode": int(np.max(abs(u["operation"][0] - u["mode"][0])) > 1e-6),
                "peak_um": t,
            }
        )
    out = {}
    for k, pieces in rows.items():
        g = {**obj, "panels": pieces}
        status = "ok"
        try:
            parse_output(compact(g), "geometry")
        except ERRORS:
            status = "generation_rejected"
        out[k] = {"status": status, "geometry": g}
    return {"panels": stats, "outputs": out}


@torch.no_grad()
def run(
    features, data, serial, plain, paired, root, tower, cells, pilot, full, published
):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    key = digest(paired / "paired.json")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": key,
        "modules": [
            digest(Path(m.__file__))
            for m in (store, image, original, shape, fit, fit.reg)
        ],
        "helpers": signature(
            ("score_stitch_program", "audit_stitch_novelty", "predict_stitch_program")
        ),
        "syntax": digest(Path("sewable/gen/stitch_program.py")),
    }
    path = root / (STUDY + "_pilot")
    if pilot:
        check(not full)
        _, meta = bank(paired, 128)
        path.mkdir(exist_ok=True)
        if not published:
            record_json(path / "done.json", {"tag": tag, "fit": meta})
        check(read(path / "done.json") == {"tag": tag, "fit": meta})
        print(meta, digest(path / "done.json"), flush=True)
        return
    check(
        read(path / "done.json")["tag"] == tag
        and read(root / original.STUDY / "protocol.json")["paired"] == key
    )
    b, meta = bank(paired, 10000)
    print(meta, flush=True)
    orders = rankings(features, data, serial, plain, paired, root, tower, cells)
    tag.update(
        {
            "pilot": digest(path / "done.json"),
            "fit": meta,
            "votes": VOTES,
            "archives": {original.STUDY: BASE},
            "order": hashlib.sha256(orders.tobytes()).hexdigest(),
        }
    )
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: draw(items[0], b, orders, i - 1),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in fit.original.height.ARGS:
        p.add_argument(k, type=Path)
    for k in ("pilot", "full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
