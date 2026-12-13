"""Find the first retrieval depth with a valid pair of cut witnesses for each target."""

import argparse
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import supervision
from audit_panel_splices import parse
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from score_live_address import cohorts
from seam_fragments import signature
from torch.nn.functional import normalize
from train_pair_readout import backbone

from sewable.gen.train import target_of


def catalog(seq):
    head, tail = defaultdict(list), defaultdict(list)
    for j, (words, states) in enumerate(seq):
        for k in range(1, len(words) + 1):
            head[words[:k]].append((j, k == len(words)))
        for k in range(len(words)):
            tail[states[k], words[k:]].append((j, k == 0))
    return head, tail


def earliest(t, db, order):
    w, s = t
    best = {}
    for k in range(1, len(w)):
        a = db[0].get(w[:k], ())
        b = db[1].get((s[k], w[k:]), ())
        if not a or not b:
            continue
        for label, strict, same in (
            ("any", False, True),
            ("inside", True, True),
            ("distinct", True, False),
        ):
            left = sorted(order[j] for j, end in a if not (strict and end))[:2]
            right = sorted(order[j] for j, end in b if not (strict and end))[:2]
            for u in left:
                for v in right:
                    if same or u != v:
                        hit = (max(u, v), u, v, k)
                        if label not in best or hit < best[label]:
                            best[label] = hit
    return {k: list(v) for k, v in best.items()}


def report(rows):
    result = []
    groups = [(t, "all", g, len(g)) for t, g in cohorts(rows)]
    hard = [r for r in rows if r["unseen"] and r["population"] == "other"]
    groups.append(("unseen_other", "novel", [r for r in hard if r["novel"]], len(hard)))
    for tag, sub, g, n in groups:
        if not g:
            continue
        seq = [r for r in g if r["two"]]
        result.append(
            {
                "support": tag,
                "subset": sub,
                "n": n,
                "eligible": len(g),
                "two": len(seq),
                "inside": sum("inside" in r["best"] for r in seq),
                "distinct": sum("distinct" in r["best"] for r in seq),
                **{
                    "depth_" + str(u): sum(
                        r["best"].get("distinct", [10001])[0] <= u for r in seq
                    )
                    for u in (8, 32, 64, 128, 256, 512, 1024)
                },
                "retained": sum(r["serial"] for r in seq),
            }
        )
    return result


@torch.no_grad()
def run(features, data, serial, plain, paired, archive, pred, score, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    _, bank, cfg2 = backbone(features, data, serial, plain, "train")
    (a, af), (b, bf), (c, cf) = [
        inputs(d, "all", m)
        for d, m in (
            (archive, "audit_panel_splices"),
            (pred, "predict_panel_splices"),
            (score, "score_panel_splices"),
        )
    ]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or cfg != cfg2
        or not a["data"] == b["data"] == digest(data / "protocol.json")
        or b["model"] != digest(plain / "done.json")
        or b["paired"] != digest(paired / "paired.json")
        or c["pred"] != digest(pred / "all/done.json")
        or digest(data / "shapes.npz")
        != read(data / "protocol.json")["files"]["shapes.npz"]
        or digest(paired / "geometry.val.jsonl")
        != read(paired / "paired.json")["val"]["geometry"]["sha256"]
    ):
        raise ValueError("Archive drift")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        seq = f["steps"][:, 0]
        offsets = f["offsets"]
    raw = [parse(seq[i:j].tolist(), True) for i, j in pairwise(offsets)]
    keys = {w: j for j, (w, _) in enumerate(raw)}
    if len(keys) != b["unique"]:
        raise ValueError("Wrong normalization")
    index = list(keys.values())
    labels = [keys[w] for w, _ in raw]
    db = catalog([raw[j] for j in index])
    sim = normalize(x) @ normalize(bank).T
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **a["helpers"],
                **b["helpers"],
                **signature(
                    (
                        "audit_panel_splices",
                        "predict_panel_splices",
                        "score_panel_splices",
                        "score_live_address",
                    )
                ),
            },
            "source": [digest(d / "all/done.json") for d in (archive, pred, score)],
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, example in enumerate(records(paired / "geometry.val.jsonl"), 1):
        if first and i > 8:
            break
        f = f"case_{i:03d}.json"
        ar = checked(archive, af, i)
        p = checked(pred, bf, i)
        g = checked(score, cf, i)
        ids = {}
        for j in sim[i - 1].argsort(descending=True, stable=True).tolist():
            ids.setdefault(labels[j], j)
        if (
            p["retrieved"] != list(ids.values())[:32]
            or g["input"] != bf[f]
            or ar["input"] != g["base"]
        ):
            raise ValueError("Unpaired sources")
        inv = {j: k for k, j in enumerate(ids, 1)}
        order = [inv[j] for j in index]
        obj = json.loads(target_of(example))
        t = parse(
            supervision({**obj, "relations": [0] * len(obj["stitches"])})[1], True
        )
        best = earliest(t, db, order)
        two = len(ar["exact"]["train"]) == 2
        if two != (t[0] not in keys and "any" in best) or bool(g["access"][2]) != (
            best.get("distinct", [10001])[0] <= 32
        ):
            raise ValueError("Invalid join")
        r = {
            "rank": i,
            "source": stamp,
            "input": [af[f], bf[f], cf[f]],
            "two": two,
            "best": best,
            "serial": g["serial"],
            **{k: g[k] for k in ("population", "unseen", "novel")},
        }
        record_json(out / f, r)
        files[f] = digest(out / f)
        rows.append(r)
    if len(rows) != (8 if first else 500):
        raise ValueError("Missing paths")
    finish(out, "first" if first else "all", files, {"depth.csv": report(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "paired",
        "archive",
        "pred",
        "score",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
