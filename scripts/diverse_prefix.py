"""Controlled width-eight search with a soft quota on indistinguishable progress states."""

import argparse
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
from beam_anonymous import BATCH, WIDTH, mask
from beam_prefix import archive, choices, load, sources, verify_greedy
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

QUOTA = 2


def prune(scores, states, quota=QUOTA):
    """Keep up to two branches at each panel, opened and live stitch count, then refill."""
    n, width, vocab = scores.shape
    if not 0 < quota <= width or vocab != VOCAB or len(states) != n * width:
        raise ValueError("Invalid quota or state")
    if quota == width:
        return scores.flatten(1).topk(width, dim=1, sorted=True)
    best, ix = scores.flatten(1).topk(4 * width, dim=1, sorted=True)
    parent = ix // vocab + width * torch.arange(n)[:, None]
    token = ix % vocab
    panel, _, live, closed = states[parent].unbind(-1)
    opens = (token >= OPEN) & (token < CLOSE)
    keys = torch.stack(
        [
            panel + (token == NEXT),
            closed + live + opens,
            live + opens - (token >= CLOSE).long(),
        ],
        2,
    )
    # Only the high-scoring shortlist can displace a slot. Preserve the top path.
    same = (keys[:, :, None, :] == keys[:, None, :, :]).all(-1)
    prior = torch.arange(ix.size(1))
    before = prior[None, :] < prior[:, None]
    eligible = ((same & before).sum(2) < quota) & best.isfinite()
    order = prior[None, :] + (~eligible).long() * ix.size(1)
    chosen = order.topk(width, dim=1, largest=False).indices.sort(dim=1).values
    return best.gather(1, chosen), ix.gather(1, chosen)


@torch.no_grad()
def search(model, x, width=WIDTH, quota=QUOTA):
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
        logp, ix = prune(scores, states, quota)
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


def helpers():
    return {**sources(), **signature(("beam_prefix",))}


def run(features, data, serial, plain, counts, blind, beam, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg, greedy = load(features, data, serial, plain, counts, blind)
    meta, baseline = archive(beam, "all")
    part = "first" if first else "all"
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["paired"] != cfg["paired"]
        or meta["blind"] != digest(blind / "done.json")
    ):
        raise ValueError("Wrong baseline")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "baseline": digest(beam / "all/done.json"),
            "quota": QUOTA,
            "width": WIDTH,
            "batch": BATCH,
            "paired": cfg["paired"],
        },
    )
    stamp = digest(out / "protocol.json")
    n = 8 if first else 500
    files = {}
    for i in range(0, n, BATCH):
        chunk = x[i : i + BATCH]
        old = baseline[i : i + BATCH]
        verify_greedy(greedy[i : i + BATCH], [r["one"] for r in old])
        if i == 0 and search(net, chunk, WIDTH, WIDTH) != [r["beam"] for r in old]:
            raise ValueError("Unrestricted pruning changed beam")
        f = out / f"batch_{i + 1:03d}.json"
        if not f.exists():
            paths = search(net, chunk)
            record_json(
                f,
                {
                    "source": stamp,
                    "start": i,
                    "beam": paths,
                    "picks": [choices(b) for b in paths],
                },
            )
        v = read(f)
        if (
            v["start"] != i
            or v["source"] != stamp
            or len(v["beam"]) != len(old)
            or v["picks"] != [choices(b) for b in v["beam"]]
        ):
            raise ValueError("Bad cache")
        files[f.name] = digest(f)
        if i % 80 == 0:
            print(i + len(chunk), flush=True)
    folder = out / part
    folder.mkdir(exist_ok=True)
    record_json(folder / "done.json", {"source": stamp, "files": files, "n": n})
    print("complete", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "counts", "blind", "beam", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
