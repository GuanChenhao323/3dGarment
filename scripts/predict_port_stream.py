"""Blind greedy sewing streams and shared constrained free-edge reconstruction."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import torch
from anonymous_model import legal
from anonymous_pattern import END, FREE, LIMIT, NEXT, PAD, START
from predict_stitch_program import digest, read, record_json
from train_pair_readout import backbone
from train_port_stream import (
    MAX_GAP,
    MODES,
    Plan,
    expand,
    factor,
    helpers,
    step,
    trajectory,
)

ARMS = ("dense", "refilled", "ports")


def fill(events, scores):
    """Maximize additive logits subject to at least three edges per panel."""
    if scores.shape != (len(events), MAX_GAP + 1) or not np.isfinite(scores).all():
        raise ValueError("Invalid gap logits")
    start = 0
    gaps = scores.argmax(1).tolist()
    for i, t in enumerate(events):
        if t not in (NEXT, END):
            continue
        need = 3 - (i - start)
        if need > 0 and sum(gaps[start : i + 1]) < need:
            choices = product(range(MAX_GAP + 1), repeat=i - start + 1)
            gaps[start : i + 1] = max(
                (v for v in choices if sum(v) >= need),
                key=lambda v: sum(float(scores[start + j, g]) for j, g in enumerate(v)),
            )
        start = i + 1
    if start != len(events) or not events or events[-1] != END:
        raise ValueError("Unclosed path")
    return gaps


@torch.no_grad()
def reduced(net, x):
    if net.training:
        raise ValueError("Evaluation only")
    n = len(x)
    image = net.image(x)
    prev = torch.full((n, 1), START, dtype=torch.long)
    states = [(0, 0, 0, 0)] * n
    paths = [{"status": "limit", "actions": [], "masked": 0} for _ in states]
    memory = None
    for _ in range(LIMIT):
        idx = torch.tensor(
            [s[:3] if s else (0, 0, 0) for s in states], dtype=torch.long
        )
        h, memory = net.forward_plan(net.features(image, prev, idx[:, None, :]), memory)
        logits = net.next_event(h[:, 0, :]).numpy()
        if not np.isfinite(logits).all():
            raise ValueError("Invalid sewing logits")
        prev = torch.full_like(prev, PAD)
        for i, s in enumerate(states):
            if s is None:
                continue
            mask = legal((s[0], 3, s[2], s[3]))
            mask[FREE] = False
            token = int(np.where(mask, logits[i], -np.inf).argmax())
            paths[i]["masked"] += int(token != logits[i].argmax())
            paths[i]["actions"].append(token)
            states[i] = step(s, token)
            prev[i, 0] = token
            if states[i] is None:
                paths[i]["status"] = "ok"
        if not any(states):
            break
    return paths


def restore(path, events, scores):
    gaps = fill(events, scores)
    overflow = len(events) + sum(gaps) > LIMIT
    return {
        **path,
        "events": events,
        "gaps": gaps,
        "status": "overflow" if overflow else "ok",
        "actions": [] if overflow else expand(events, gaps),
    }


@torch.no_grad()
def refill(net, x, paths, dense):
    ans = [{**r, "events": r["actions"], "actions": []} for r in paths]
    idx = [i for i, r in enumerate(paths) if r["status"] == "ok"]
    if not idx:
        return ans
    events = [
        factor(paths[i]["actions"])[0] if dense else paths[i]["actions"] for i in idx
    ]
    rows = [torch.tensor(trajectory(e)) for e in events]
    scores = net(
        x[idx],
        torch.nn.utils.rnn.pad_sequence(rows, batch_first=True),
        torch.tensor(list(map(len, rows))),
    ).numpy()
    for i, e, s in zip(idx, events, scores, strict=True):
        ans[i] = restore(paths[i], e, s[: len(e)])
    return ans


@torch.no_grad()
def run(features, data, serial, plain, fit, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    meta = read(fit / "protocol.json")
    trained = read(fit / "done.json")
    stamp = digest(fit / "protocol.json")
    small = meta["small"]
    if (
        meta["source"] != digest(plain / "done.json")
        or len(x) != 500
        or meta["helpers"] != helpers()
        or trained["source"] != stamp
        or meta["n"] != (128 if small else 10000)
        or (not small and meta["orders"] != cfg["orders"])
    ):
        raise ValueError("Wrong training")
    models = {}
    for m in MODES:
        path = fit / (m + ".pt")
        marker = fit / (m + ".json")
        proof = read(marker)
        if (
            trained["files"][m] != digest(marker)
            or proof["source"] != stamp
            or proof["mode"] != m
            or proof["weights"] != digest(path)
            or len(proof["epochs"]) != len(meta["orders"])
        ):
            raise ValueError("Wrong checkpoint")
        net = Plan(x.shape[1], m == "gaps")
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[m] = net.eval()
    out.mkdir(exist_ok=True, parents=True)
    x = x[: 8 if small else 500]
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "paired": cfg["paired"],
            "fit": digest(fit / "done.json"),
            "n": len(x),
        },
    )
    dense = models["dense"].propose(x)
    ports = reduced(models["ports"], x)
    files = {}
    for m, paths in zip(
        ARMS,
        [
            dense,
            refill(models["gaps"], x, dense, True),
            refill(models["gaps"], x, ports, False),
        ],
        strict=True,
    ):
        if len(paths) != len(x):
            raise ValueError("Missing path")
        for i, r in enumerate(paths, 1):
            r["rank"] = i
        path = out / (m + ".json")
        record_json(path, paths)
        files[m] = digest(path)
        print(m, len(paths), dict(Counter(r["status"] for r in paths)), flush=True)
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "fit", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
