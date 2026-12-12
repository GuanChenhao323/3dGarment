"""Mask only panel delimiters and future closure feasibility in the serial decoder."""

from collections import Counter, defaultdict
from itertools import pairwise

import numpy as np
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
    advance,
    context,
)


def admissible(state, sizes):
    panel, j, live, closed = state
    remaining = sum(sizes[panel:]) - j
    if j > sizes[panel] or live > remaining:
        raise ValueError("Impossible prefix")
    mask = np.zeros(VOCAB, bool)
    if j == sizes[panel]:
        if panel + 1 < len(sizes):
            mask[NEXT] = True
        elif live == 0 and closed:
            mask[END] = True
    else:
        mask[FREE] = live < remaining and bool(live or closed or remaining > 2)
        mask[OPEN:CLOSE] = live < MAX_LIVE and remaining >= live + 2
        mask[CLOSE : CLOSE + live] = True
    if not mask.any():
        raise ValueError("No completion")
    return mask


def read_plan(tokens):
    states = context(tokens)
    sizes = []
    opened = []
    pairs = []
    idx = 0
    for v, st in zip(tokens, states, strict=True):
        if v in (NEXT, END):
            sizes.append(st[1])
            continue
        if OPEN <= v < CLOSE:
            opened.append((idx, int(v - OPEN) % 2))
        if v >= CLOSE:
            i, f = opened.pop(-(int(v) - CLOSE + 1))
            pairs.append((i, idx, f))
        idx += 1
    if not pairs or opened or sum(sizes) != idx:
        raise ValueError("Bad incidence")
    return sizes, tuple(sorted(pairs))


def decode(model, x, layouts):
    import torch

    if (
        model.training
        or len(x) != len(layouts)
        or any(not v or min(v) < 3 or len(v) + sum(v) > LIMIT for v in layouts)
    ):
        raise ValueError("Unexpected layout")
    n = len(x)
    img = model.image(x)
    states = [(0, 0, 0, 0)] * n
    prev = torch.full((n, 1), START, dtype=torch.long)
    memory = None
    paths = [[] for _ in states]
    for _ in range(LIMIT):
        ij = torch.tensor([s[:3] if s else (0, 0, 0) for s in states])
        h, memory = model.forward_plan(
            model.features(img, prev, ij[:, None, :]), memory
        )
        scores = model.next_event(h[:, 0, :]).detach().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite probabilities")
        chosen = []
        for i, s in enumerate(states):
            if s is None:
                chosen.append(PAD)
                continue
            m = admissible(s, layouts[i])
            t = int(np.where(m, scores[i], -np.inf).argmax())
            chosen.append(t)
            paths[i].append(t)
            states[i] = advance(s, t)
        if not any(states):
            break
        prev = torch.tensor(chosen)[:, None]
    if any(states):
        raise ValueError("Did not terminate")
    results = []
    for path, sizes in zip(paths, layouts, strict=True):
        actual, pairs = read_plan(path)
        if actual != sizes:
            raise ValueError("Layout mismatch")
        results.append(pairs)
    return results


def training(steps, offsets):
    library = defaultdict(Counter)
    multiset = set()
    for i, j in pairwise(offsets):
        sizes, pairs = read_plan(steps[i:j, 0].tolist())
        library[tuple(sizes)][pairs] += 1
        multiset.add(tuple(sorted(sizes)))
    return {k: max(hist, key=hist.get) for k, hist in library.items()}, multiset


def canonical(pairs):
    return [(min(a, b), max(a, b), int(f)) for a, b, f in pairs]


def slot_scores(pred, target):
    def parts(pairs):
        p = canonical(pairs)
        used = {x for a, b, _ in p for x in (a, b)}
        if len(used) != 2 * len(p):
            raise ValueError("Nonexclusive")
        return used, {(a, b) for a, b, _ in p}, set(p)

    def f1(a, b):
        return 2 * len(a & b) / (len(a) + len(b)) if a or b else 0.0

    a, b, c = parts(pred)
    x, y, z = parts(target)
    return {
        "sewn_f1": f1(a, x),
        "pair_f1": f1(b, y),
        "flip_f1": f1(c, z),
        "tp": len(b & y),
        "oriented_tp": len(c & z),
        "pred": len(b),
        "target": len(y),
    }
