"""Reread identical directed sewing graphs in the two orders used for training."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import PAD
from direct_gather_mode import finish
from draw_contact_continuations import SIZE
from draw_port_stream import checked
from predict_contact_order import restore
from predict_stitch_program import digest, read, record_json
from rank_contact_sets import candidates, input_record
from score_anonymous_beam import shape
from seam_fragments import signature
from train_contact_order import arrange, materialize
from train_pair_readout import backbone
from train_part_aux import states

METHODS = ("mean", "mixed", "alternate", "shifted", "lift")


def orders(t):
    g = shape(t)
    links = sorted({tuple(sorted((a[0], b[0]))) for a, b, _ in g[1] if a[0] != b[0]})
    if not links:
        return [t]
    n = min(len(links), 4)
    result = []
    for j in range(n):
        a, b = links[j * len(links) // n]
        tail = [p for p in g[0] if p not in (a, b)]
        for x, y in ((a, b), (b, a)):
            result.append(arrange(g, [x, y, *tail]))
    return result


def evaluate(net, images, plans):
    # A candidate may occur in both pools or have repeated serializations.
    lookup = {}

    def slot(t):
        return lookup.setdefault(tuple(t), len(lookup))

    groups = [(slot(t), [slot(s) for s in orders(t)]) for t in plans]
    keys = list(lookup)
    scores = []
    for offset in range(0, len(keys), 32):
        part = keys[offset : offset + 32]
        rows = torch.nn.utils.rnn.pad_sequence(
            [materialize(t) for t in part], batch_first=True
        ).repeat(2, 1, 1)
        logits = net.next_event(
            states(net, images.repeat_interleave(len(part), 0), rows)
        )
        tokens = rows[:, :, 0]
        likelihood = logits.log_softmax(-1).gather(2, tokens.unsqueeze(2)).squeeze(2)
        mask = tokens != PAD
        average = (likelihood * mask).double().sum(1) / mask.sum(1)
        if not torch.isfinite(average).all():
            raise ValueError("Invalid event score")
        scores.extend(average.view(2, -1).T.tolist())
    return [(scores[i], [scores[j] for j in ids]) for i, ids in groups]


def combine(item, score):
    native, alternates = score
    original = item["logp"] / len(item["actions"])
    if abs(native[0] - original) > 1e-4:
        raise ValueError(f"Failed original replay {native[0]} vs {original}")
    alt = [sum(z) / len(z) for z in zip(*alternates, strict=True)]
    mixed = (original + alt[0]) / 2
    shifted = (native[1] + alt[1]) / 2
    return {
        "mean": original,
        "mixed": mixed,
        "alternate": alt[0],
        "shifted": shifted,
        "lift": mixed - shifted,
    }


def choose(scores):
    return {
        k: max(
            range(len(scores)),
            key=lambda j: (scores[j][k], scores[j]["mean"]),
            default=None,
        )
        for k in METHODS
    }


def rank(net, images, pools):
    plans = [r["actions"] for group in pools.values() for r in group]
    scored = iter(evaluate(net, images, plans))
    result = {}
    for arm, group in pools.items():
        raw = [next(scored) for _ in group]
        scores = [combine(z, s) for z, s in zip(group, raw, strict=True)]
        result[arm] = {"pick": choose(scores), "raw": raw, "scores": scores}
    return result


@torch.no_grad()
def run(features, data, serial, plain, weights, blind, full, out, first):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    models, proof = restore(weights, plain, x, cfg, False)
    meta = read(full / "protocol.json")
    src = read(full / "all/done.json")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and src["source"] == digest(full / "protocol.json")
        and meta["helpers"] == signature(meta["helpers"])
        and meta["paired"] == cfg["paired"]
        and meta["old"] == digest(blind / "all/done.json")
        and read(blind / "all/done.json")["source"] == digest(blind / "protocol.json")
        and read(blind / "protocol.json")["fit"] == proof
    ):
        raise ValueError("Unexpected cohort or model")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "fit": proof,
            "paired": cfg["paired"],
            "shift": SIZE // 2,
            "full": digest(full / "all/done.json"),
            "helpers": signature(
                (
                    "train_contact_order",
                    "score_anonymous_beam",
                    "train_part_aux",
                    "rank_contact_sets",
                    "anonymous_pattern",
                    "train_pair_readout",
                    "predict_contact_order",
                    "draw_contact_continuations",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Changed pilot")
    files = {}
    for i in range(1, 1 + (8 if first else SIZE)):
        f = f"internal_{i:03d}.json"
        name = f"case_{i:03d}.json"
        r = input_record(full, src, f, i, "internal")
        if not first and i <= 8:
            row = checked(out, pilot["files"], i)
            if row["input"] != src["files"][f]:
                raise ValueError("Changed pilot plan")
        else:
            v = rank(
                models["contact"], x[[i - 1, (i - 1 + SIZE // 2) % SIZE]], candidates(r)
            )
            record_json(
                out / name,
                {"source": stamp, "rank": i, "input": src["files"][f], "pools": v},
            )
        files[name] = digest(out / name)
        if i % 8 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "weights", "blind", "full", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
