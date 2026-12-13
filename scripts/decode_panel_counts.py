"""Run a frozen edge decoder under a per-panel opening/closing/free budget."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anonymous_model import legal
from anonymous_pattern import CLOSE, END, FREE, LIMIT, NEXT, OPEN, PAD, START, advance
from beam_prefix import load
from direct_gather_mode import finish
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_panel_counts import Planner, examples, extract, propose, sources

BLIND = ("predicted", "shifted")


def restrict(state, left, last):
    mask = legal(state)
    a, b, c = left
    mask[OPEN:CLOSE] &= a > 0
    mask[CLOSE:] &= b > 0
    mask[FREE] &= c > 0
    mask[NEXT] &= not last and not sum(left)
    mask[END] &= last and not sum(left)
    if min(left) < 0 or not mask.any():
        raise ValueError("No permitted action")
    return mask


@torch.no_grad()
def decode(net, x, plans):
    if net.training or len(plans) != len(x):
        raise ValueError("Wrong batch")
    for p in plans:
        if p is not None:
            examples(p)
    image = net.image(x)
    states = [(0, 0, 0, 0) if p else None for p in plans]
    left = [list(p[0]) if p else None for p in plans]
    prev = torch.full((len(x), 1), START)
    actions = [[] if p else None for p in plans]
    forced = [0] * len(x)
    memory = None
    for _ in range(LIMIT):
        idx = torch.tensor([s[:3] if s else (0, 0, 0) for s in states])
        h, memory = net.forward_plan(net.features(image, prev, idx[:, None, :]), memory)
        logits = net.next_event(h[:, 0]).numpy()
        if not np.isfinite(logits).all():
            raise ValueError("Invalid score")
        prev = torch.full_like(prev, PAD)
        for k, s in enumerate(states):
            if s is None:
                continue
            r = left[k]
            m = restrict(s, r, s[0] + 1 == len(plans[k]))
            token = int(np.where(m, logits[k], -np.inf).argmax())
            forced[k] += int(token != np.where(legal(s), logits[k], -np.inf).argmax())
            if token == NEXT:
                left[k] = list(plans[k][s[0] + 1])
            elif token != END:
                r[2 if token == FREE else int(token >= CLOSE)] -= 1
            actions[k].append(token)
            prev[k, 0] = token
            states[k] = advance(s, token)
        if not any(states):
            break
    outputs = []
    for a, p, k in zip(actions, plans, forced, strict=True):
        if a is not None and extract(a) != list(map(tuple, p)):
            raise ValueError("Changed counts")
        outputs.append(
            {"plan": list(map(list, p)) if p else None, "actions": a, "forced": k}
        )
    return outputs


def shifted_batch(x, start, n):
    return x[(torch.arange(start, start + n) - 1) % len(x)]


def helpers():
    return signature(
        (
            "beam_prefix",
            "decode_panel_counts",
            "anonymous_model",
            "anonymous_pattern",
            "train_panel_counts",
            "predict_remaining_counts",
        )
    )


def trained(fit, plain, x, cfg, first):
    run = read(fit / "protocol.json")
    done = read(fit / "done.json")
    if (
        run["source"] != digest(plain / "done.json")
        or run["helpers"] != sources()
        or run["paired"] != cfg["paired"]
        or (run["small"] and not first)
        or (not run["small"] and run["orders"] != cfg["orders"])
        or done["weights"] != digest(fit / "final.pt")
        or done["source"] != digest(fit / "protocol.json")
        or len(done["history"]) != len(run["orders"])
    ):
        raise ValueError("Unsealed plan model")
    net = Planner(x.shape[1])
    net.load_state_dict(
        torch.load(fit / "final.pt", map_location="cpu", weights_only=True)
    )
    return net.eval()


def run(features, data, serial, plain, counts, blind, fit, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    net, x, cfg, old = load(features, data, serial, plain, counts, blind)
    model = trained(fit, plain, x, cfg, first)
    n = 8 if first else 500
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "helpers": helpers(),
            "paired": cfg["paired"],
            "model": digest(fit / "done.json"),
            "prefix": digest(blind / "done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(0, n, 8):
        z = x[i : i + 8]
        check = [v["actions"] if v["status"] == "ok" else None for v in old[i : i + 8]]
        replay = decode(net, z, [extract(t) if t else None for t in check])
        if any(
            r["actions"] != a or r["forced"] for r, a in zip(replay, check, strict=True)
        ):
            raise ValueError("Prefix mismatch")
        pred = propose(model, z)
        shifted = propose(model, shifted_batch(x, i, len(z)))
        outputs = [decode(net, z, p) for p in (pred, shifted)]
        for j, values in enumerate(zip(*outputs, strict=True), i + 1):
            f = out / f"case_{j:03d}.json"
            record_json(
                f, {"rank": j, "source": stamp, **dict(zip(BLIND, values, strict=True))}
            )
            files[f.name] = digest(f)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "counts", "blind", "fit", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
