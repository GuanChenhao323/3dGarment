"""Read the actual width-eight search and test unsigned structural prefixes."""

import math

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
from beam_anonymous import WIDTH, mask, search
from measure_external_fronts import key
from score_anonymous_beam import shape
from torch.overrides import TorchFunctionMode


def unsigned_token(t):
    return OPEN if OPEN <= t < CLOSE else t


class Observe(TorchFunctionMode):
    """Observe, without substituting, the actual top-k decisions."""

    def __init__(self):
        super().__init__()
        self.selected = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        if func is torch.Tensor.topk:
            scores, indices = output
            if (
                args[0].shape != (len(indices), WIDTH * VOCAB)
                or indices.shape[1] != WIDTH
            ):
                raise ValueError("Unexpected top-k call")
            self.selected.append((scores.tolist(), indices.tolist()))
        return output


def replay_tree(choices, i, expected):
    root = {}
    paths = [(root, (), 0.0)] + [None] * (WIDTH - 1)
    for scores, inds in choices:
        new = []
        for value, idx in zip(scores[i], inds[i], strict=True):
            if value == -math.inf:
                new.append(None)
                continue
            parent, t = divmod(idx, VOCAB)
            node, hist, _ = paths[parent]
            if t == PAD:
                if not hist or hist[-1] != END:
                    raise ValueError("Early padding")
            else:
                node = node.setdefault(unsigned_token(t), {})
                hist = hist + (t,)
            new.append((node, hist, value))
        paths = new
    actual = [
        {"actions": list(p[1]), "logp": p[2]}
        for p in paths
        if p and p[1] and p[1][-1] == END
    ]
    if not choices or actual != expected:
        raise ValueError("Trace did not reproduce completed beam")
    return root


def trace(net, x, archive):
    with Observe() as observer:
        predicted = search(net, x, WIDTH)
    if predicted != archive:
        raise ValueError("Changed predictions")
    return [replay_tree(observer.selected, i, p) for i, p in enumerate(predicted)]


def partners(graph):
    sizes, pairs = graph
    if (
        min(sizes.values()) < 3
        or not pairs
        or len(pairs) > MAX_LIVE
        or sum(sizes.values()) + len(sizes) > LIMIT
    ):
        raise ValueError("Outside audited language")
    key(graph)
    mate = {}
    for a, b, _ in pairs:
        mate[a] = b
        mate[b] = a
    return mate


def edges(p, size, shift, live, mate):
    for j in range(size):
        e = p, (j + shift) % size
        if e not in mate:
            yield FREE
        elif e in live:
            index = live.index(e)
            depth = len(live) - index - 1
            live.pop(index)
            yield CLOSE + depth
        else:
            live.append(mate[e])
            yield OPEN


def survival(graph, root):
    """Existence over orders and cyclic starts. Never combine distinct parents."""
    sizes, _ = graph
    mate = partners(graph)
    if len(sizes) < 2:
        raise ValueError("Need two panels")
    hit = [0] * 4

    def visit(remaining, stack, node, depth):
        for p in remaining:
            for start in range(sizes[p]):
                cur = node
                live = list(stack)
                for t in edges(p, sizes[p], start, live, mate):
                    cur = cur.get(t)
                    if cur is None:
                        break
                else:
                    hit[2 * depth] = 1
                    branch = cur.get(NEXT if len(remaining) > 1 else END)
                    if branch is None:
                        continue
                    hit[2 * depth + 1] = 1
                    if depth == 1 or visit(remaining - {p}, live, branch, depth + 1):
                        return True
        return False

    visit(set(sizes), [], root, 0)
    return dict(zip(("edges1", "panel1", "edges2", "panel2"), hit, strict=True))


def ordered(graph, external):
    sizes, _ = graph
    mate = partners(graph)
    live = []
    tokens = []
    for p in sorted(sizes) if external else sizes:
        tokens.extend(edges(p, sizes[p], 0, live, mate))
        tokens.append(NEXT)
    tokens[-1] = END
    if live or key(shape(tokens)) != key(graph):
        raise ValueError("Reference path changed topology")
    return tokens


@torch.no_grad()
def teacher(net, x, targets):
    """Supply structural prefixes and greedily fill opener direction and flip."""
    states = [context(t) for t in targets]
    image = net.image(x)
    prev = torch.full((len(x), 1), START, dtype=torch.long)
    memory = None
    records = [[] for t in targets]
    for j in range(max(map(len, targets))):
        s = torch.tensor([seq[j] if j < len(seq) else (0, 0, 0, 0) for seq in states])
        allowed = mask(s, torch.zeros(len(s), dtype=torch.bool))
        h, memory = net.forward_plan(net.features(image, prev, s[:, None, :3]), memory)
        lp = net.next_event(h[:, 0]).log_softmax(-1)
        if not torch.isfinite(lp).all():
            raise ValueError("Invalid logits")
        prev = torch.full_like(prev, PAD)
        for i, t in enumerate(targets):
            if j >= len(t):
                continue
            a = t[j]
            if a == OPEN:
                a += int(lp[i, OPEN:CLOSE].argmax())
            if not allowed[i, a]:
                raise ValueError("Unreachable target")
            prev[i, 0] = a
            records[i].append(
                [
                    a,
                    float(lp[i, a]),
                    int(allowed[i, END]),
                    float(lp[i, END]),
                    int((lp[i] > lp[i, a]).logical_and(allowed[i]).sum()) + 1,
                ]
            )
    return records
