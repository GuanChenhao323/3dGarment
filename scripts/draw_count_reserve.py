"""Reserve up to four of eight paths for alternative seam counts at equal decoder cost."""

import argparse
import json
import math
from pathlib import Path

import torch
from anonymous_pattern import (
    CLOSE,
    END,
    FREE,
    LIMIT,
    NEXT,
    OPEN,
    PAD,
    START,
    VOCAB,
    context,
)
from beam_anonymous import WIDTH, mask, search
from beam_prefix import choices
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_role_amount import (
    backbone,
    generate,
    heads,
    load,
    receivers,
    restore,
    training,
    vectors,
)
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.gen.stitch_program import compact


def select(scores, states):
    n, width, v = scores.shape
    if width != 8 or v != VOCAB:
        raise ValueError("Frozen width and vocabulary")
    # The next prefix has one seam per closed pair or still-open endpoint.
    vals, indices = scores.flatten(1).topk(32, dim=1, sorted=True)
    action = indices % v
    before = (states[:, 2] + states[:, 3]).reshape(n, width)
    counts = (
        before.gather(1, indices // v) + ((action >= OPEN) & (action < CLOSE)).long()
    )
    pos = torch.arange(32).expand(n, -1)
    repeated = (counts[:, :, None] == counts[:, None, :]).tril(-1).any(dim=2)
    eligible = ~repeated & (vals >= vals[:, 7:8] - math.log(width)) & vals.isfinite()
    priority = torch.where((pos < 4) | eligible, pos, pos + 32)
    chosen = priority.topk(width, dim=1, largest=False).indices.sort(dim=1).values
    return vals.gather(1, chosen), indices.gather(1, chosen)


# Keep recurrence, masking and termination identical to beam_anonymous.search.
@torch.no_grad()
def reserve(model, x, width=WIDTH):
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
        logp, ix = select(scores, states)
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


def choose(b):
    j = choices(b)["mean"]
    return None if j is None else b[j]["actions"]


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    weights,
    model,
    order,
    draw,
    out,
    first,
):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = vectors(weights, cfg, plain, relations, fit)
    learned = load(model, cfg, plain, relations)
    nets, proof = restore(order, plain, x, cfg, False)
    tables = training(data, cfg["paired"])
    ctx = (
        net,
        heads(relations, plain, cfg),
        recv["independent"],
        vec,
        {"separate": learned["separate"]},
        tables,
    )
    prior = read(draw / "protocol.json")
    archive = read(draw / "all/done.json")
    if (
        short
        or small
        or not out.resolve().is_relative_to(Path.home().resolve())
        or prior["order"] != proof
        or prior["helpers"] != signature(prior["helpers"])
        or prior["code"] != digest(Path(__file__).with_name("draw_role_amount.py"))
        or archive["source"] != digest(draw / "protocol.json")
        or prior["paired"] != cfg["paired"]
        or prior["training"] != digest(data / "protocol.json")
        or prior["weights"]
        != [digest(f / "done.json") for f in (plain, relations, fit, weights, model)]
    ):
        raise ValueError("Wrong generator")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "baseline": digest(draw / "all/done.json"),
            "helpers": signature(
                (*prior["helpers"], "draw_role_amount", "anonymous_pattern")
            ),
            "width": 8,
            "elite": 4,
            "pool": 32,
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    if not first:
        pilot = read(out / "first/done.json")
        for i in range(113, 121):
            checked(out, pilot["files"], i)
            name = f"case_{i:03d}.json"
            files[name] = pilot["files"][name]
    changed = 0
    for start in range(112 if first else 120, 120 if first else 500, 8):
        batch = x[start : min(start + 8, 500)]
        original = search(nets["contact"], batch, 8) if first else None
        beams = reserve(nets["contact"], batch)
        for i, b in enumerate(beams, start + 1):
            name = f"case_{i:03d}.json"
            before = checked(draw, archive["files"], i)
            if first and before["beam"] != original[i - start - 1]:
                raise ValueError("Changed baseline")
            same = choose(before["beam"]) == choose(b)
            if same:
                entry = before["entry"]
            else:
                entry = generate(ctx, x[i - 1 : i], i, b)
                changed += 1
            row = {
                "rank": i,
                "source": stamp,
                "baseline": archive["files"][name],
                "beam": b,
                "pick": choices(b)["mean"],
                "entry": entry,
                "changed": int(not same),
            }
            record_json(out / name, json.loads(compact(row)))
            files[name] = digest(out / name)
        print(start + len(batch), changed, flush=True)
    if len(files) != (8 if first else 388):
        raise ValueError("Missing design")
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "weights",
        "model",
        "order",
        "draw",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
