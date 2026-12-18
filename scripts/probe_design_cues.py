"""Read region-level construction counts from frozen image and description inputs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import backbone, train_rows
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_caption_blocks import sparse, study
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from scipy.linalg import solve
from seam_fragments import signature
from train_caption_topology import HASHES, words_for

REGIONS = ("torso", "neck", "sleeve", "wrist", "waist", "skirt", "leg", "ankle")
KINDS = ("panels", "self", "internal", "crossing")
WIDTH = len(REGIONS) * len(KINDS)
ARMS = ("prior", "image", "text", "both", "rotate")
FIVE = ("joint", "silent", "caption", "transfer", "cache")
CACHE = "f5fb549bd950a2731eadf43fd5866b203b3dab894ae91c99dd7030ce70a7ca87"
SPEC = Path("docs/design-cues.md")


def region(name):
    if name.startswith("sl_"):
        return "wrist"
    if name.startswith("pant_"):
        return "ankle" if "_cuff_" in name else "leg"
    if name.startswith(("ins_skirt_", "skirt_")):
        return "skirt"
    if name.startswith("wb_"):
        return "waist"
    if name.startswith(("left_", "right_")):
        if name.endswith("torso"):
            return "torso"
        if "_sleeve_" in name:
            return "sleeve"
        if "_collar_" in name or name.endswith("_hood"):
            return "neck"
    raise ValueError("Unmapped family")


def contributions(k, v):
    if not v:
        return []
    i = 4 * REGIONS.index(region(k[0]))
    if len(k) == 1:
        return [(i, 1)]
    j = 4 * REGIONS.index(region(k[1]))
    if i == j:
        return [(i + (1 if k[0] == k[1] else 2), len(v))]
    return [(i + 3, len(v)), (j + 3, len(v))]


def counts(plan):
    z = [0] * WIDTH
    for k, v in plan.items():
        for slot, amount in contributions(k, v):
            z[slot] += amount
    return z


def train_counts(keys, vocab, y):
    mat = np.zeros((sum(map(len, vocab)), WIDTH), np.int16)
    offset = 0
    for k, opts in zip(keys, vocab, strict=True):
        for v in opts:
            for j, m in contributions(k, v):
                mat[offset, j] = m
            offset += 1
    z = np.zeros((len(y), WIDTH), np.int32)
    for col in y.T:
        z += mat[col]
    return z


def fit(x, y, test):
    mean = x.mean(axis=0)
    base = y.mean(axis=0)
    a = x - mean
    b = y - base
    if len(x) >= x.shape[1]:
        gram = a.T @ a
        gram.flat[:: len(gram) + 1] += 1
        w = solve(gram, a.T @ b, assume_a="pos")
    else:
        gram = a @ a.T
        gram.flat[:: len(gram) + 1] += 1
        w = a.T @ solve(gram, b, assume_a="pos")
    return base + (test - mean) @ w


def predict(img, text, y, n):
    def unit(v):
        z = v.double().numpy()
        return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1.0e-12)

    x = unit(img)
    w = unit(text)
    mask = w.any(axis=1)
    train = mask[:n]
    active = mask[n:]
    if not (
        len(y) == n
        and len(x) == len(w) == n + 500
        and np.isfinite(x).all()
        and np.isfinite(w).all()
    ):
        raise ValueError("Bad information inputs")
    if n == 10000 and train.sum() != 7556:
        raise ValueError("Wrong train coverage")
    labels = y[train]
    categories = [np.unique(col).tolist() for col in labels.T]
    targets = np.column_stack(
        [col[:, None] == v for col, v in zip(labels.T, categories, strict=True)]
    ).astype(float)
    pred = {"prior": np.tile(targets.mean(0), (500, 1))}
    for k, a in (("image", x), ("text", w), ("both", np.hstack([x, w]) / np.sqrt(2.0))):
        pred[k] = fit(a[:n][train], targets, a[n:])
    pred["text"][~active] = pred["prior"][~active]
    pred["both"][~active] = pred["image"][~active]
    order = np.arange(500)
    for group in (active, ~active):
        ids = np.flatnonzero(group)
        order[ids] = np.roll(ids, len(ids) // 2)
    if np.any(order == np.arange(500)) or active.sum() != 337:
        raise ValueError("Invalid rotation")
    pred["rotate"] = pred["both"][order]
    if not all(np.isfinite(a).all() for a in pred.values()):
        raise ValueError("Unstable estimates")
    return categories, pred, order, int(train.sum())


def nominate(scores, categories, offered):
    best = None
    modes = []
    offset = 0
    for j, cat in enumerate(categories):
        s = scores[offset : offset + len(cat)]
        offset += len(cat)
        a = int(np.argmax(s))
        v = cat[a]
        modes.append(v)
        options = {r[j] for r in offered}
        if v in options:
            continue
        margin = float(
            s[a] - max((s[i] for i, b in enumerate(cat) if b in options), default=0.0)
        )
        if margin > 0 and (best is None or margin > best["margin"]):
            best = {"question": j, "value": v, "margin": margin}
    if offset != len(scores):
        raise ValueError("Missing scores")
    return {"modes": modes, "flag": best}


def parents(root):
    p, m, f, vocab = study(root)
    q = root / "normalization_plans"
    c, g = inputs(q, "all", "plan_graph_normalization")
    if not (digest(q / "all/done.json") == CACHE and m["paired"] == c["paired"]):
        raise ValueError("Different cache")
    return p, q, f, g, vocab, m, c


def candidates(a, b, vocab):
    plans = {**a["plans"], "cache": b["plans"]["cache"]}
    if plans["joint"] != b["plans"]["joint"]:
        raise ValueError("Image baseline changed")
    return {k: counts(sparse(vocab, plans[k])) for k in FIVE}


@torch.no_grad()
def run(features, data, serial, plain, paired, words, root, small, first, replay):
    private(root)
    torch.set_num_threads(1)
    p, q, f, g, vocab, m, c = parents(root)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    _, test, cfg2 = backbone(features, data, serial, plain, "val")
    if not (
        cfg == cfg2
        and cfg["paired"] == m["paired"]
        and digest(words / "all/done.json") == HASHES["all"]
    ):
        raise ValueError("Wrong sources")
    n = 128 if small else 10000
    out = root / "design_cues"
    out.mkdir(exist_ok=True)
    proto = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **m["helpers"],
            **c["helpers"],
            **signature(
                (
                    "plan_caption_blocks",
                    "audit_port_exchanges",
                    "train_caption_topology",
                    "train_amount_text",
                    "boundary_bundles",
                    "train_pair_readout",
                )
            ),
        },
        "sources": [digest(p / "all/done.json"), CACHE, HASHES["all"]],
        "spec": digest(SPEC),
        "paired": cfg["paired"],
    }
    if not small and read(out / "fit_pilot.json")["config"] != proto:
        raise ValueError("Missing fit pilot")
    keys, opts, y, _ = train_rows(data, paired, cfg, n)
    if not small and (
        keys != list(vocab) or list(map(len, opts)) != list(map(len, vocab.values()))
    ):
        raise ValueError("Different slots")
    z = train_counts(keys, opts, y.numpy())
    t = words_for(words, cfg["paired"], "all", True)
    v = words_for(words, cfg["paired"], "all", False)
    categories, scores, order, used = predict(
        torch.cat((x[:n], test)), torch.cat((t[:n], v)), z, n
    )
    if small:
        record_json(
            out / "fit_pilot.json",
            {"config": proto, "train": n, "used": used, "classes": categories},
        )
        print(digest(out / "fit_pilot.json"))
        return
    meta = {**proto, "classes": categories, "n": n, "used": used}
    if replay:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Wrong protocol")
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        u = checked(p, f, i)
        b = checked(q, g, i)
        if bool(v[i - 1].any()) != u["available"]:
            raise ValueError("Description mismatch")
        offered = candidates(u, b, vocab)
        estimates = {
            k: nominate(scores[k][i - 1], categories, list(offered.values()))
            for k in ARMS
        }
        r = {
            "rank": i,
            "input": [f[name], g[name]],
            "offered": offered,
            "estimates": estimates,
            "available": u["available"],
            "rotated_rank": int(order[i - 1]) + 1,
        }
        if replay and checked(out, idx, i) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Replay mismatch")
        rows.append(r)
    if not replay:
        seal(out, meta, rows, first)
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "words", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("small", "first", "replay"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
