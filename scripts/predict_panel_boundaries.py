"""Blind length-stratified search for initial panel pairs."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import END, NEXT, advance
from direct_gather_mode import finish
from draw_external_fronts import SAMPLE, N, images, roster
from predict_contact_order import restore, unpack_tree
from predict_stitch_program import digest, read, record_json
from restart_first_panel import collapse, replay, trim
from seam_fragments import signature
from train_contact_order import ARMS
from train_pair_readout import backbone
from train_part_aux import states

POLICIES = ("ranked", "stratified")
SOURCES = ("internal", "original")
HORIZON = 28


def encode(path):
    state = (0, 0, 0, 0)
    rows = []
    for t in path:
        if state is None:
            raise ValueError("Extra action")
        rows.append((t, *state[:3]))
        state = advance(state, t)
    return torch.tensor(rows, dtype=torch.long)


def scores(net, x, candidates):
    ordered = sorted(candidates)
    ret = {}
    for j in range(0, len(ordered), 256):
        batch = ordered[j : j + 256]
        idx = [i for i, p in batch]
        rows = torch.nn.utils.rnn.pad_sequence(
            [encode(p) for i, p in batch], batch_first=True
        )
        lp = net.next_event(states(net, x[idx], rows)).log_softmax(-1)
        y = rows[:, :, 0]
        s = lp.gather(-1, y.unsqueeze(-1)).squeeze(-1).masked_fill(y == 0, 0).sum(
            -1
        ) / (y != 0).sum(-1)
        if not torch.isfinite(s).all():
            raise ValueError("Nonfinite score")
        for name, v in zip(batch, s.tolist(), strict=True):
            ret[name] = v
    return ret


def choose(ranked):
    if len(set(ranked)) != len(ranked):
        raise ValueError("Repeated prefix")
    used = set()
    top = []
    for v in ranked:
        if len(v) not in used:
            used.add(len(v))
            top.append(v)
    if len(top) > 8:
        raise ValueError("Too many lengths")
    top.extend([v for v in ranked if v not in top][: 8 - len(top)])
    return {"ranked": ranked[:8], "stratified": top}


def second(p):
    return p[-1] in (END, NEXT) and p.count(NEXT) + p.count(END) == 2


@torch.no_grad()
def generate(net, x, trees):
    old = replay(net, x, [()] * len(x), 10)
    if any(collapse(p) != trim(q, 10) for p, q in zip(old, trees, strict=True)):
        raise ValueError("Short beam changed")
    starts = {
        (i, p + (NEXT,))
        for i, paths in enumerate(old)
        for p in paths
        if len(p) >= 3 and NEXT not in p and END not in p
    }
    first = scores(net, x, starts)
    pools = [
        choose(
            sorted((p for j, p in starts if j == i), key=lambda p: (-first[i, p], p))
        )
        for i in range(len(x))
    ]
    requests = sorted(
        {(i, p) for i, pool in enumerate(pools) for v in pool.values() for p in v}
    )
    ends = {}
    for j in range(0, len(requests), 32):
        batch = requests[j : j + 32]
        idx, prefix = zip(*batch, strict=True)
        paths = replay(net, x[list(idx)], prefix, HORIZON)
        for k, seq in zip(batch, paths, strict=True):
            if k[1] not in seq:
                raise ValueError("Lost forced prefix")
            ends[k] = {p for p in seq if second(p)}
    values = scores(net, x, {(i, p) for (i, _), paths in ends.items() for p in paths})
    results = []
    for i, pool in enumerate(pools):
        r = {}
        for policy, prefixes in pool.items():
            pairs = sorted(
                {p for a in prefixes for p in ends[i, a]},
                key=lambda p: (-values[i, p], p),
            )
            r[policy] = {
                "starts": [[list(a), first[i, a]] for a in prefixes],
                "pairs": [[list(p), values[i, p]] for p in pairs],
            }
        results.append(r)
    return results


def run(features, data, serial, plain, fit, pred, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    nets, proof = restore(fit, plain, x, cfg, False)
    state = torch.load(plain / "final.pt", map_location="cpu", weights_only=True)
    cases = roster()
    b = read(pred / "protocol.json")
    pb = read(pred / "all/done.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or b["small"]
        or b["fit"] != proof
        or b["paired"] != cfg["paired"]
        or pb["source"] != digest(pred / "protocol.json")
        or b["helpers"] != signature(b["helpers"])
    ):
        raise ValueError("Unexpected study")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "restart_first_panel",
                    "predict_contact_order",
                    "train_part_aux",
                    "trace_panel_search",
                    "beam_anonymous",
                    "draw_external_fronts",
                )
            ),
            "prior": digest(pred / "all/done.json"),
            "external": b["external"],
            "paired": b["paired"],
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Changed pilot")
    saved = {}
    for arm in SOURCES:
        width = 8 if arm == "internal" else N
        for lo in range(0, width if first else N * SAMPLE, width):
            if arm == "internal":
                img = x[lo : lo + width]
                hashes = [None] * width
            else:
                hashes, keep, img = images(cases[lo : lo + N], state, False)
                if len(keep) != width:
                    raise ValueError("Missing image")
            prior = []
            for j, h in enumerate(hashes):
                name = f"{arm}_{lo + j + 1:03d}.json"
                if digest(pred / name) != pb["files"][name]:
                    raise ValueError("Changed predictions")
                v = read(pred / name)
                if v["image"] != h or v["input"] != arm or v["rank"] != lo + j + 1:
                    raise ValueError("Unpaired")
                prior.append(v)
            outputs = {
                m: generate(nets[m], img, [unpack_tree(r[m]["tree"]) for r in prior])
                for m in ARMS
            }
            for j in range(width):
                name = f"{arm}_{lo + j + 1:03d}.json"
                entry = {
                    "rank": lo + j + 1,
                    "input": arm,
                    "source": stamp,
                    "prior": pb["files"][name],
                    **{m: outputs[m][j] for m in ARMS},
                }
                dest = out / name
                if not first and lo == 0:
                    if digest(dest) != pilot["files"][name] or read(dest) != entry:
                        raise ValueError("Pilot changed")
                else:
                    record_json(dest, entry)
                saved[name] = digest(dest)
            print(arm, lo + width, flush=True)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("features", "data", "serial", "plain", "fit", "pred", "out"):
        ap.add_argument(arg, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
