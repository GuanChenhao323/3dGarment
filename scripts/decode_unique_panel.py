"""Prevent duplicate encodings before beam pruning without changing model weights."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import CLOSE, END, FREE, LIMIT, NEXT, OPEN, PAD, START
from beam_prefix import choices
from direct_gather_mode import finish
from predict_joint_assignment import infer, load
from predict_panel_sequence import distinct, legal, limits, restore, update
from predict_panel_sequence import helpers as original
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

MODES = ("unique", "closed")


def trie(bank):
    # State zero is the root, one is a prefix that cannot return to the vocabulary.
    edges = [{}, {}]
    terminals = set()
    for word in bank.values():
        node = 0
        for t in word:
            if t not in edges[node]:
                edges[node][t] = len(edges)
                edges.append({})
            node = edges[node][t]
        terminals.add(node)
    step = torch.zeros(len(edges), CLOSE + 2, dtype=torch.long)
    for i, row in enumerate(edges):
        for k in (OPEN, CLOSE, FREE):
            step[i, k] = row.get(k, 1)
    return step, torch.tensor([i in terminals for i in range(len(edges))])


def restrict(allowed, mode, known):
    if mode == "unique":
        allowed[known, NEXT] = False
    elif mode == "closed":
        allowed[:, [FREE, OPEN, CLOSE]] = False
    else:
        raise ValueError("Invalid mode")
    return allowed


@torch.no_grad()
def search(net, x, bank, mode, width):
    if mode not in MODES or net.training or width < 1:
        raise ValueError("Invalid search")
    sizes = limits(bank)
    vocab = len(bank) + CLOSE + 1
    n = len(x)
    z = n * width
    step_to, is_word = trie(bank)
    node = torch.zeros(z, dtype=torch.long)
    image = net.image(x).repeat_interleave(width, dim=0)
    prev = torch.full((z, 1), START)
    state = torch.zeros(z, 5, dtype=torch.long)
    done = torch.zeros(z, dtype=torch.bool)
    history = torch.zeros(z, LIMIT + 1, dtype=torch.long)
    logp = torch.full((n, width), -torch.inf)
    logp[:, 0] = 0
    memory = None
    for step in range(LIMIT + 1):
        h, memory = net.forward_plan(
            net.features(image, prev, state[:, None, :3]), memory
        )
        logits = net.next_event(h[:, 0])
        if not torch.isfinite(logits).all():
            raise ValueError("Bad scores")
        prob = logits.log_softmax(-1)
        prob[done, PAD] = 0
        prob.masked_fill_(
            ~restrict(legal(state, done, sizes, True), mode, is_word[node]), -torch.inf
        )
        scores = logp[:, :, None] + prob.view(n, width, vocab)
        logp, ix = scores.flatten(1).topk(width, dim=1, sorted=True)
        src = (ix // vocab + width * torch.arange(n)[:, None]).flatten()
        token = (ix % vocab).flatten()
        token[~torch.isfinite(logp.flatten())] = PAD
        node = step_to[node[src], token.clamp_max(CLOSE + 1)]
        history = history[src]
        history[:, step] = token
        memory = tuple(v.index_select(1, src) for v in memory)
        done = done[src] | (token == END)
        state = update(state[src], token, sizes)
        prev = token[:, None]
        if (done | ~torch.isfinite(logp.flatten())).all():
            break
    results = []
    for i in range(n):
        paths = []
        for j in range(width):
            pos = i * width + j
            if done[pos] and torch.isfinite(logp[i, j]):
                seq = history[pos].tolist()
                paths.append((seq[: seq.index(END) + 1], float(logp[i, j])))
        results.append(distinct(paths, bank))
    return results


def generate(net, m, models, x, bank):
    greedy = search(net, x, bank, m, 1)
    beams = search(net, x, bank, m, 8)
    output = []
    items = []
    ids = []
    for i, ((one, _), (beam, dups)) in enumerate(zip(greedy, beams, strict=True)):
        if dups:
            raise ValueError("Duplicate structure")
        output.append(
            {"one": one, "beam": beam, "picks": choices(beam), "duplicates": dups}
        )
        for p in one + beam:
            if p["literal"] != p["novel"] or (m == "closed" and p["literal"]):
                raise ValueError("Non-class event")
            items.append(p)
            ids.append(i)
    for start in range(0, len(items), 16):
        block = items[start : start + 16]
        values = infer(
            models, x[ids[start : start + 16]], [p["actions"] for p in block]
        )
        for p, v in zip(block, values, strict=True):
            p.update(v)
    return output


def helpers():
    return {**original(), **signature(("decode_unique_panel",))}


def run(features, data, serial, plain, fit, stream, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models, x, cfg = load(features, data, serial, plain, fit, first)
    nets, bank = restore(stream, cfg, plain, x, first)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or read(stream / "protocol.json")["small"]
        != read(fit / "protocol.json")["small"]
    ):
        raise ValueError("Wrong output or split")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "helpers": helpers(),
            "small": read(stream / "protocol.json")["small"],
            "paired": cfg["paired"],
            "fit": digest(fit / "done.json"),
            "stream": digest(stream / "done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    n = 8 if first else 500
    for start in range(0, n, 8):
        rows = {
            m: generate(nets["mixed"], m, models, x[start : start + 8], bank)
            for m in MODES
        }
        for j in range(len(x[start : start + 8])):
            i = start + j + 1
            f = out / f"case_{i:03d}.json"
            record_json(
                f, {"rank": i, "source": stamp, **{m: v[j] for m, v in rows.items()}}
            )
            files[f.name] = digest(f)
        if start % 80 == 0:
            print(start + j + 1, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "fit", "stream", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
