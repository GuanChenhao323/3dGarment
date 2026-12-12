"""Post-hoc support and image intervention for frozen anonymous proposals."""

import argparse
import json
from bisect import bisect_left
from collections import Counter
from itertools import islice, pairwise
from pathlib import Path

import numpy as np
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, context, supervision
from audit_stitch_novelty import records
from predict_stitch_program import digest, read, record_json
from stitch_topology import contour_key, structure
from summarize_visual_mates import write

from sewable.gen.train import target_of


def rings(sizes, seams):
    """Rotate each boundary, relabel neighbours by first visit, preserve self-pair offsets."""
    mates = {}
    for a, b, f in seams:
        mates[a] = (b, int(f))
        mates[b] = (a, int(f))
    for p, n in sizes.items():

        def rotate(k, p=p, n=n):
            ids = {}
            for j in range(n):
                i = (k + j) % n
                if (p, i) not in mates:
                    yield (0,)
                    continue
                (q, r), f = mates[p, i]
                if q == p:
                    yield (1, f, (r - i) % n)
                else:
                    yield (2, f, ids.setdefault(q, len(ids)))

        yield min(tuple(rotate(k)) for k in range(n))


def support(vocab, tokens):
    """Maximum training prefix length, measured before predicting token at this index."""
    x = bytes(tokens)
    j = bisect_left(vocab, x)

    def match(y):
        return next(
            (i for i, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y))
        )

    return max(match(y) for y in vocab[max(0, j - 1) : j + 1])


def event(t):
    if t in (END, NEXT):
        return "boundary"
    if t == FREE:
        return "free"
    if OPEN <= t < CLOSE:
        return "opener"
    if t >= CLOSE:
        return "pointer"
    raise ValueError("Unknown event")


def diagnose(tokens, pred, edge):
    i = next(
        (i for i, (a, b) in enumerate(zip(tokens, pred, strict=True)) if a != b),
        len(tokens),
    )
    same = i == len(tokens)
    sides = (
        not same
        and OPEN <= tokens[i] < CLOSE
        and OPEN <= pred[i] < CLOSE
        and (tokens[i] - pred[i]) % 2 == 0
    )
    return {
        "same": int(same),
        "early": int(i < edge),
        "at": int(not same and i == edge),
        "late": int(not same and i > edge),
        "side": int(sides),
        "first": i,
    }


def sources(paired, data, limit):
    cfg = read(data / "protocol.json")
    ref = read(paired / "paired.json")
    if (
        cfg["pilot"]
        or cfg["paired"] != digest(paired / "paired.json")
        or any(
            digest(paired / f"geometry.{s}.jsonl") != ref[s]["geometry"]["sha256"]
            for s in ("train", "val")
        )
        or cfg["files"]["shapes.npz"] != digest(data / "shapes.npz")
    ):
        raise ValueError("Wrong split or training stream")
    with np.load(data / "shapes.npz", allow_pickle=False) as arr:
        offsets = arr["offsets"]
        actions = arr["steps"][:, 0]
    if len(offsets) != 10001 or actions.min() < END or actions.max() > 255:
        raise ValueError("Invalid sequences")
    vocab = sorted(bytes(map(int, actions[i:j])) for i, j in pairwise(offsets))
    keys = set()
    parts = set()
    panels = set()
    ids = set()
    for r in records(paired / "geometry.train.jsonl"):
        ids.add(r["design_id"])
        g = structure(json.loads(target_of(r)))
        key = contour_key(*g)
        keys.add(key)
        parts.update(key)
        panels.update(rings(*g))
    if len(ids) != 10000:
        raise ValueError("Train IDs")
    out = []
    for i, r in enumerate(islice(records(paired / "geometry.val.jsonl"), limit)):
        if r["split"] != "val" or r["design_id"] in ids:
            raise ValueError("Leakage")
        ids.add(r["design_id"])
        o = json.loads(target_of(r))
        g = structure(o)
        key = contour_key(*g)
        t = supervision({**o, "relations": [0] * len(o["stitches"])})[1]
        edge = support(vocab, t)
        if key not in keys and edge == len(t):
            raise ValueError("Inconsistent topology")
        out.append(
            {
                "rank": i + 1,
                "unseen": int(key not in keys),
                "single": int(len(key) == 1),
                "components": int(set(key) <= parts),
                "rings": int(set(rings(*g)) <= panels),
                "edge": edge,
                "tokens": t,
            }
        )
    if len(out) != limit or (limit == 500 and sum(r["unseen"] for r in out) != 111):
        raise ValueError("Unexpected validation support")
    return out


def run(paired, features, data, fit, predictions, out, first):
    import torch
    from anonymous_model import legal
    from predict_anonymous import models_and_data, trajectory

    torch.set_num_threads(1)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cfg = read(predictions / "protocol.json")
    if (
        cfg["pilot"]
        or cfg["paired"] != digest(paired / "paired.json")
        or any(digest(predictions / k) != v for k, v in cfg["files"].items())
    ):
        raise ValueError("Changed outputs")
    models, images, proofs = models_and_data(features, data, fit)
    if (
        cfg["training"] != proofs
        or cfg["code"] != digest(Path(__file__).with_name("predict_anonymous.py"))
        or cfg["data"] != digest(data / "protocol.json")
        or cfg["model"] != digest(fit / "protocol.json")
    ):
        raise ValueError("Mismatched networks")
    if len(images) != 500:
        raise ValueError("Wrong image split")
    rows = sources(paired, data, 8 if first else 500)
    protocol = {
        "code": digest(Path(__file__)),
        "model": proofs,
        "inputs": digest(predictions / "protocol.json"),
        "first": first,
        "shift": 1,
        "helpers": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "predict_anonymous",
                "anonymous_model",
                "anonymous_pattern",
                "stitch_topology",
            )
        },
    }
    groups = []
    events = []
    for arm, model in models.items():
        saved = read(predictions / arm / "legal" / "actions.json")
        if len(saved) != 500:
            raise ValueError("Missing proposal")
        for mode, x in (("aligned", images), ("shifted", images.roll(1, 0))):
            for i, r in enumerate(rows):
                t = r["tokens"]
                allow = torch.from_numpy(np.stack([legal(s) for s in context(t)]))
                with torch.no_grad():
                    logits = model(
                        x[i : i + 1], trajectory(t)[None], torch.tensor([len(t)])
                    )[0][0]
                    probs = logits.masked_fill(~allow, -torch.inf).log_softmax(-1)
                    pred = probs.argmax(-1).tolist()
                    cost = -probs[torch.arange(len(t)), t]
                if not torch.isfinite(cost).all():
                    raise ValueError("Unsupported action")
                d = diagnose(t, pred, r["edge"])
                if mode == "aligned":
                    j = d["first"]
                    if saved[i]["actions"][: j + 1] != pred[: j + 1]:
                        raise ValueError("Initial greedy path failed to replay")
                count = Counter()
                for j, (a, b) in enumerate(zip(t, pred, strict=True)):
                    for k in (
                        event(a),
                        "all_events",
                        (
                            "prefix"
                            if j < r["edge"]
                            else "branch" if j == r["edge"] else "suffix"
                        ),
                    ):
                        count[k] += 1
                        count[k + "_wrong"] += int(a != b)
                        count[k + "_cost"] += float(cost[j])
                        count[k + "_first"] += int(j == d["first"])
                r.setdefault(arm, {})[mode] = {**d, "events": dict(count)}
            for split in ("total", "seen", "unseen"):
                rr = [
                    r
                    for r in rows
                    if split == "total" or r["unseen"] == int(split == "unseen")
                ]
                if not rr:
                    continue
                subset = [r[arm][mode] for r in rr]
                meta = {"arm": arm, "mode": mode, "support": split, "n": len(rr)}
                sums = Counter()
                for e in subset:
                    sums.update(e["events"])
                groups.append(
                    dict(
                        **meta,
                        **{
                            k: sum(r[k] for r in rr)
                            for k in ("single", "components", "rings")
                        },
                        **{
                            k: sum(e[k] for e in subset)
                            for k in ("same", "early", "at", "late", "side")
                        },
                        supported=sum(r["edge"] == len(r["tokens"]) for r in rr),
                    )
                )
                for k in (
                    "all_events",
                    "prefix",
                    "branch",
                    "suffix",
                    "boundary",
                    "free",
                    "opener",
                    "pointer",
                ):
                    n = sums[k]
                    if n:
                        events.append(
                            dict(
                                **meta,
                                event=k,
                                steps=n,
                                wrong=sums[k + "_wrong"],
                                first=sums[k + "_first"],
                                nll_micro=round(sums[k + "_cost"] * 1e6 / n),
                            )
                        )
    out.mkdir(parents=True, exist_ok=False)
    record_json(out / "protocol.json", protocol)
    record_json(out / "details.json", rows)
    write(out / "summary.csv", groups)
    write(out / "events.csv", events)
    print("complete", len(groups), len(events))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "features", "data", "fit", "predictions", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
