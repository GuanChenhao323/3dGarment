"""Anonymous boundary fragments. One port for each still-open seam, ordered by opening time."""

import hashlib
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from anonymous_pattern import CLOSE, END, FREE, LIMIT, NEXT, OPEN, context
from layout_control import read_plan
from predict_stitch_program import digest, read


def split(tokens):
    states = context(tokens)
    start = 0
    panels = []
    for j, v in enumerate(tokens):
        if v in (NEXT, END):
            panels.append(
                bytes(
                    [
                        states[start][2],
                        *(
                            OPEN + (x - OPEN) % 2 if OPEN <= x < CLOSE else x
                            for x in tokens[start:j]
                        ),
                    ]
                )
            )
            start = j + 1
    return tuple(panels)


def join(panels):
    seq = [v for row in panels for v in (*row[1:], NEXT)]
    if not seq or len(seq) > LIMIT:
        raise ValueError("Invalid length")
    seq[-1] = END
    if split(seq) != panels:
        raise ValueError("Incompatible seam interface")
    return read_plan(seq)


def encode(sizes, links):
    ends = {}
    for u, v, f in links:
        i, j = sorted([int(u), int(v)])
        if i == j or i in ends or j in ends or f not in (0, 1):
            raise ValueError("Invalid seam")
        ends[i] = (j, f)
        ends[j] = (i, f)
    live = []
    tokens = []
    offset = 0
    for n in sizes:
        for i in range(offset, offset + n):
            if i not in ends:
                tokens.append(FREE)
                continue
            j, f = ends[i]
            if j > i:
                tokens.append(OPEN + int(f))
                live.append(i)
            else:
                r = live.index(j)
                tokens.append(CLOSE + len(live) - r - 1)
                live.pop(r)
        offset += n
        tokens.append(NEXT)
    tokens[-1] = END
    result = split(tokens)
    if join(result) != (
        list(sizes),
        tuple(sorted((min(a, b), max(a, b), f) for a, b, f in links)),
    ):
        raise ValueError("Missing or changed seam")
    return result


def corpus(data):
    meta = read(data / "protocol.json")
    path = data / "shapes.npz"
    if meta["files"]["shapes.npz"] != digest(path):
        raise ValueError("Changed training set")
    with np.load(path, allow_pickle=False) as f:
        steps, offsets = f["steps"], f["offsets"]
    rows = []
    for i, j in pairwise(offsets):
        tokens = steps[i:j, 0].tolist()
        v = split(tokens)
        if join(v) != read_plan(tokens):
            raise ValueError("Normalization changed incidence")
        rows.append(v)
    return rows


def reduced(parts, kind):
    if kind == "lengths":
        return tuple(len(x) - 1 for x in parts)
    if kind == "actions":
        return tuple(x[1:] for x in parts)
    if kind == "ports":
        return parts
    raise ValueError("Unknown code")


class Index:
    def __init__(self, rows, kind):
        self.kind = kind
        self.whole, self.left, self.right, self.single = (
            defaultdict(list) for _ in range(4)
        )
        for i, parts in enumerate(rows):
            t = reduced(parts, kind)
            self.whole[t].append(i)
            for x in set(t):
                self.single[x].append(i)
            for j in range(1, len(t)):
                self.left[t[:j]].append(i)
                self.right[t[j:]].append(i)
        for lib in (self.whole, self.left, self.right, self.single):
            for k, ids in lib.items():
                lib[k] = np.array(ids, dtype=np.int32)

    def support(self, parts, rank):
        """Minimum neighbourhood sizes. End fragments must be proper, individual panels need not be."""
        t = reduced(parts, self.kind)
        missing = len(rank) + 1

        def best(lib, k):
            return int(rank[lib[k]].min()) if k in lib else missing

        full = best(self.whole, t)
        single = max(best(self.single, k) for k in t)
        cut = min(
            (
                max(best(self.left, t[:j]), best(self.right, t[j:]))
                for j in range(1, len(t))
            ),
            default=missing,
        )
        return {"whole": full, "splice": min(cut, full), "atoms": single}


def neighbours(features, data, fit, plan):
    import torch
    from mate_image_features import load
    from predict_layout import restore
    from predict_slots import models

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, _ = models(features, data, fit)
    planner = restore(features, fit, plan, x)
    cfg = read(fit / "protocol.json")
    u = torch.from_numpy(load(features, "train", cfg["pilot"]))
    u = ((u - u.mean(0)) / u.std(0).clamp_min(0.01)).clamp(-5, 5)
    if hashlib.sha256(u.numpy().tobytes()).hexdigest() != cfg["images"]:
        raise ValueError("Mismatched training descriptors")
    with torch.no_grad():

        def embed(v):
            return torch.nn.functional.normalize(planner.encoder(v), dim=1)

        s = embed(x) @ embed(u).T
        if not torch.isfinite(s).all():
            raise ValueError("Nonfinite similarity")
        return s.argsort(dim=1, descending=True, stable=True).numpy(), s.numpy()


def signature(files):
    return {k: digest(Path(__file__).with_name(k + ".py")) for k in files}


def seal(out, features, data, fit, plan, script, helpers):
    from predict_stitch_program import record_json

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    order, scores = neighbours(features, data, fit, plan)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(script),
            "fit": digest(fit / "protocol.json"),
            "data": digest(data / "protocol.json"),
            "plan": digest(plan / "done.json"),
            "helpers": signature(
                (
                    "seam_fragments",
                    "layout_control",
                    "train_layout",
                    "predict_layout",
                    "predict_slots",
                    "anonymous_pattern",
                    *helpers,
                )
            ),
            "ranking": hashlib.sha256(order.tobytes()).hexdigest(),
            "similarity": hashlib.sha256(scores.tobytes()).hexdigest(),
        },
    )
    return order, scores
