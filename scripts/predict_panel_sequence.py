"""Decode images to mixed panel and literal paths, then globally assign seam partners."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import CLOSE, END, FREE, LIMIT, MAX_LIVE, NEXT, OPEN, PAD, START
from audit_panel_words import expand, words
from beam_prefix import choices
from direct_gather_mode import finish
from predict_joint_assignment import infer, load
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_panel_sequence import RATE, STREAMS, PanelPlan, sources


def restore(folder, cfg, plain, x, first):
    meta = read(folder / "protocol.json")
    done = read(folder / "done.json")
    if (
        meta["source"] != digest(plain / "done.json")
        or meta["paired"] != cfg["paired"]
        or meta["helpers"] != sources()
        or done["source"] != digest(folder / "protocol.json")
        or set(done["files"]) != set(STREAMS)
        or (meta["small"] and not first)
        or (not meta["small"] and meta["orders"] != cfg["orders"])
    ):
        raise ValueError("Wrong stream models")
    bank = {CLOSE + 1 + i: tuple(w) for i, w in enumerate(meta["words"])}
    if meta["rate"] != RATE or (not meta["small"] and len(bank) != 937):
        raise ValueError("Wrong vocabulary")
    nets = {}
    for m in STREAMS:
        mark = folder / (m + ".json")
        detail = read(mark)
        f = folder / (m + ".pt")
        if (
            done["files"][m] != digest(mark)
            or detail["weights"] != digest(f)
            or detail["mode"] != m
            or detail["source"] != done["source"]
            or len(detail["history"]) != len(meta["orders"])
        ):
            raise ValueError("Changed stream checkpoint")
        net = PanelPlan(x.size(1), CLOSE + 1 + len(bank))
        net.load_state_dict(torch.load(f, weights_only=True, map_location="cpu"))
        nets[m] = net.eval()
    return nets, bank


def limits(bank):
    result = []
    for k, w in bank.items():
        if k != CLOSE + 1 + len(result) or len(w) < 3 or set(w) - {OPEN, CLOSE, FREE}:
            raise ValueError("Invalid panel")
        path = [0]
        for t in w:
            path.append(path[-1] + (t == OPEN) - (t == CLOSE))
        result.append(
            [-min(path), MAX_LIVE - max(path), len(w) + 1, path[-1], w.count(CLOSE)]
        )
    return torch.tensor(result)


def legal(state, done, bounds, mixed):
    _, edges, live, closed, used = state.T
    out = torch.zeros((len(state), CLOSE + 1 + len(bounds)), dtype=torch.bool)
    out[:, END] = (edges == 0) & (live == 0) & (closed > 0)
    out[:, NEXT] = (edges >= 3) & (used < LIMIT)
    room = used + 2 <= LIMIT
    out[:, FREE] = room
    out[:, OPEN] = room & (live < MAX_LIVE)
    out[:, CLOSE] = room & (live > 0)
    if mixed:
        lo, hi, size, _, _ = bounds.T
        out[:, CLOSE + 1 :] = (
            (edges[:, None] == 0)
            & (live[:, None] >= lo)
            & (live[:, None] <= hi)
            & (used[:, None] + size <= LIMIT)
        )
    out[done] = False
    out[done, PAD] = True
    return out


def update(state, t, bounds):
    panel = t > CLOSE
    delim = (t == NEXT) | panel
    edge = (t == FREE) | (t == OPEN) | (t == CLOSE)
    out = state.clone()
    out[:, 0] += delim
    out[:, 1] += edge
    out[delim, 1] = 0
    out[:, 2] += (t == OPEN).long() - (t == CLOSE).long()
    out[:, 3] += t == CLOSE
    out[:, 4] += edge | (t == NEXT)
    if panel.any():
        _, _, size, delta, count = bounds[t[panel] - CLOSE - 1].T
        out[panel, 2] += delta
        out[panel, 3] += count
        out[panel, 4] += size
    return out


def distinct(paths, bank):
    seen = set()
    result = []
    known = set(bank.values())
    for tokens, score in paths:
        actions = expand(tokens, bank)
        key = tuple(actions)
        if key in seen:
            continue
        seen.add(key)
        panels = words(actions)
        result.append(
            {
                "tokens": tokens,
                "actions": actions,
                "logp": score,
                "panels": len(panels),
                "literal": tokens.count(NEXT),
                "novel": sum(w not in known for w in panels),
            }
        )
    return result, len(paths) - len(result)


@torch.no_grad()
def search(net, x, bank, mode, width):
    if mode not in STREAMS or net.training or width < 1:
        raise ValueError("Invalid search")
    sizes = limits(bank)
    vocab = len(bank) + CLOSE + 1
    n = len(x)
    z = n * width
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
        prob.masked_fill_(~legal(state, done, sizes, mode == "mixed"), -torch.inf)
        scores = logp[:, :, None] + prob.view(n, width, vocab)
        logp, ix = scores.flatten(1).topk(width, dim=1, sorted=True)
        src = (ix // vocab + width * torch.arange(n)[:, None]).flatten()
        token = (ix % vocab).flatten()
        token[~torch.isfinite(logp.flatten())] = PAD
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
        output.append(
            {"one": one, "beam": beam, "picks": choices(beam), "duplicates": dups}
        )
        for p in one + beam:
            if m == "edge" and p["literal"] != p["panels"]:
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
    return signature(
        (
            "predict_panel_sequence",
            "train_panel_sequence",
            "audit_panel_words",
            "anonymous_pattern",
            "predict_joint_assignment",
            "beam_anonymous",
            "beam_prefix",
            "train_position_stream",
            "train_joint_assignment",
            "train_port_stream",
        )
    )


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
            m: generate(net, m, models, x[start : start + 8], bank)
            for m, net in nets.items()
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
