"""Width-eight search over anonymous plans. Only image features and paired checkpoints."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import (
    CLOSE,
    END,
    FREE,
    LIMIT,
    MAX_LIVE,
    NEXT,
    OPEN,
    PAD,
    START,
    VOCAB,
    context,
)
from predict_anonymous import models_and_data
from predict_stitch_program import digest, read, record_json

from sewable.gen.stitch_program import ARMS

WIDTH = 8
BATCH = 8


def mask(states, ended):
    _, edges, live, closed = states.T
    tokens = torch.arange(VOCAB)
    allowed = (
        (tokens == FREE)
        | ((tokens >= OPEN) & (tokens < CLOSE) & (live[:, None] < MAX_LIVE))
        | ((tokens >= CLOSE) & (tokens < CLOSE + live[:, None]))
        | ((tokens == NEXT) & (edges[:, None] >= 3))
        | ((tokens == END) & ((edges >= 3) & (closed > 0) & (live == 0))[:, None])
    )
    return torch.where(ended[:, None], tokens == PAD, allowed)


@torch.no_grad()
def search(model, x, width=WIDTH):
    if model.training or width < 1:
        raise ValueError("Need an inference model and positive width")
    n = len(x)
    z = n * width
    image = model.image(x).repeat_interleave(width, dim=0)
    prev = torch.full((z, 1), START, dtype=torch.long)
    states = torch.zeros(z, 4, dtype=torch.long)
    ended = torch.zeros(z, dtype=torch.bool)
    history = torch.zeros(z, LIMIT, dtype=torch.long)
    logp = torch.full((n, width), -torch.inf)
    logp[:, 0] = 0
    memory = None
    for t in range(LIMIT):
        h, memory = model.forward_plan(
            model.features(image, prev, states[:, None, :3]), memory
        )
        logits = model.next_event(h[:, 0])
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite beam logits")
        prob = logits.log_softmax(-1)
        prob[ended, PAD] = 0
        prob.masked_fill_(~mask(states, ended), -torch.inf)
        scores = logp[:, :, None] + prob.view(n, width, VOCAB)
        logp, ix = scores.flatten(1).topk(width, dim=1, sorted=True)
        src = (ix // VOCAB + width * torch.arange(n)[:, None]).flatten()
        action = (ix % VOCAB).flatten()
        # The initial state has fewer legal actions than the beam width.
        action[~torch.isfinite(logp.flatten())] = PAD
        history = history[src]
        history[:, t] = action
        memory = tuple(v.index_select(1, src) for v in memory)
        states = states[src]
        ended = ended[src] | (action == END)
        states[:, 0] += action == NEXT
        states[:, 1] += action >= FREE
        states[action == NEXT, 1] = 0
        states[:, 2] += (action >= OPEN) & (action < CLOSE)
        states[:, 2] -= (action >= CLOSE).long()
        states[:, 3] += action >= CLOSE
        prev = action[:, None]
        if (ended | ~torch.isfinite(logp.flatten())).all():
            break
    result = []
    for i in range(n):
        paths = []
        for j in range(width):
            pos = i * width + j
            if not ended[pos] or not torch.isfinite(logp[i, j]):
                continue
            actions = history[pos].tolist()
            actions = actions[: actions.index(END) + 1]
            context(actions)
            paths.append({"actions": actions, "logp": float(logp[i, j])})
        if len({tuple(p["actions"]) for p in paths}) != len(paths):
            raise ValueError("Duplicate beam path")
        result.append(paths)
    return result


def run(features, data, fit, pred, out, pilot):
    torch.set_num_threads(1)
    models, images, weights = models_and_data(features, data, fit)
    prior = read(pred / "protocol.json")
    if (
        len(images) != 500
        or prior["pilot"]
        or prior["training"] != weights
        or prior["model"] != digest(fit / "protocol.json")
        or prior["data"] != digest(data / "protocol.json")
        or prior["code"] != digest(Path(__file__).with_name("predict_anonymous.py"))
    ):
        raise ValueError("Not the archived development model")
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Server home only")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "prediction": digest(pred / "protocol.json"),
            "width": WIDTH,
            "batch": BATCH,
            "limit": LIMIT,
        },
    )
    for arm in ARMS:
        name = f"{arm}/legal/actions.json"
        if digest(pred / name) != prior["files"][name]:
            raise ValueError("Changed greedy proposals")
        greedy = read(pred / name)
        root = out / arm
        root.mkdir(exist_ok=True)
        totals = []
        for start in range(0, 8 if pilot else 500, BATCH):
            chunk = images[start : start + BATCH]
            path = root / f"batch_{start+1:03d}.json"
            if start == 0:
                check = search(models[arm], chunk, 1)
                for actual, ref in zip(check, greedy[: len(chunk)], strict=True):
                    if bool(actual) != (ref["status"] == "ok") or (
                        actual and actual[0]["actions"] != ref["actions"]
                    ):
                        raise ValueError("Width one differs from greedy")
            if not path.exists():
                record_json(path, {"start": start, "paths": search(models[arm], chunk)})
            block = read(path)
            if block["start"] != start or len(block["paths"]) != len(chunk):
                raise ValueError("Changed batch")
            totals.extend(map(len, block["paths"]))
            if start % 80 == 0:
                print(arm, len(totals), sum(totals), flush=True)
        print("done", arm, len(totals), sum(totals), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "fit", "pred", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
