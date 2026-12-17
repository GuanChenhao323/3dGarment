"""Decode an ease cap by the probability of meeting a receiver-length tolerance."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_ease_loss import solved
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_interval_program import readouts
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_pair_readout import heads
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_interval_program import LOW, E, load
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact, expand

METHODS = ("median", "mode", "window", "restricted", "joint")
GRID = np.clip(1 / (1 - np.linspace(0, LOW, E)) - 1, 0, 0.1)


def pick(p, length, median, mode=False):
    if (
        not np.isfinite(length)
        or length <= 0
        or p.shape != (E,)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or abs(p.sum() - 1) > 1e-8
    ):
        raise ValueError("Bad receiver or probabilities")
    if mode:
        score = p
    else:
        feasible = np.abs(GRID[:, None] - GRID[None, :]) * length <= 3 * (
            1 + GRID[None, :]
        )
        score = (feasible * p).sum(1)
    winners = np.flatnonzero(score >= score.max() - 1e-14)
    k = min(winners, key=lambda i: (abs(i - median), i))
    return float(GRID[k]), float(score[k])


def policies(code, p, e, lengths):
    if code and code[0] == "gather":
        return [code] * len(METHODS)
    if len(p) != 5 or len(e) != 2 or len(lengths) != 2:
        raise ValueError("Wrong output")
    best = []
    weights = [p[0]]
    med = (e.cumsum(1) < 0.5).sum(1).clip(max=E - 1)
    for i in range(2):
        cap, mass = pick(e[i], lengths[1 - i], med[i])
        best.append(["ease", i, cap])
        weights.append(p[i + 1] * mass)
    choice = int(np.argmax(weights))
    joint = best[choice - 1] if choice else 0
    if not code:
        return [0, 0, 0, 0, joint]
    j = code[1]
    if code[0] != "ease" or abs(GRID[med[j]] - code[2]) > 1e-10:
        raise ValueError("Wrong median")
    mode = ["ease", j, pick(e[j], lengths[1 - j], med[j], True)[0]]
    return [code, mode, best[j], best[j] if weights[j + 1] > weights[0] else 0, joint]


def predict(net, x, cls, head, t, item):
    captured = []

    def reader(data):
        out = head(data)
        captured.append(out[1].double().softmax(2).numpy())
        return out

    codes, p = readouts(net, x, t, cls, {"interval": reader})["interval"]
    if codes != item["rules"] or len(captured) != 1:
        raise ValueError("Different baseline")
    obj = item["drawing"]["geometry"]
    addrs = {tuple(v) for s in obj["stitches"] for v in s[:2]}
    lens = solved(item, addrs)
    values = {k: [] for k in METHODS}
    for st, code, prob, mag in zip(obj["stitches"], codes, p, captured[0], strict=True):
        row = policies(code, prob, mag, [lens[tuple(u)] for u in st[:2]])
        for k, v in zip(METHODS, row, strict=True):
            values[k].append(v)
    for v in values.values():
        expand(obj, v)
    return values


@torch.no_grad()
def run(features, data, serial, plain, relations, trained, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    cls = heads(relations, plain, cfg)
    head = load(trained, cfg, plain, relations)["interval"]
    src = {
        "plans": "plan_conditional_links",
        "cone_draw": "draw_cone",
        "joint_ease": "attach_joint_ease",
    }
    (_a, f), (b, g), (d, _) = [inputs(root / k, "all", v) for k, v in src.items()]
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    fit = [digest(z / "done.json") for z in (plain, relations, trained)]
    if (
        len(x) != 500
        or fit != d["fit"][:3]
        or cfg["paired"] != b["paired"]
        or b["sources"]["plans"] != hashes["plans"]
    ):
        raise ValueError("Wrong fit")
    out = root / "window_draw"
    stamp = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/window-reader.md")),
        "sources": hashes,
        "fit": fit,
        "helpers": {
            **b["helpers"],
            **d["helpers"],
            **signature(
                (
                    *src.values(),
                    "draw_interval_program",
                    "audit_ease_loss",
                    "screen_panel_edits",
                    "free_boundary_lengths",
                    "train_interval_program",
                )
            ),
        },
    }
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        p = checked(root / "plans", f, i)
        c = checked(root / "cone_draw", g, i)
        if c["input"]["plans"] != f[name]:
            raise ValueError("Unpaired")
        t = p["plans"]["joint"]["actions"]
        item = c["entries"][c["owners"]["erase"]]
        rules = predict(net, x[i - 1 : i], cls, head, t, item)
        rows.append({"rank": i, "input": [f[name], g[name]], "rules": rules})
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    saved = {}
    for row in rows:
        i = row["rank"]
        name = f"case_{i:03d}.json"
        row["source"] = digest(out / "protocol.json")
        row = json.loads(compact(row))
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Changed pilot")
        record_json(out / name, row)
        saved[name] = digest(out / name)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "trained", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
