"""Verify selected commands and objective trade-offs from the frozen logits, without references."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from audit_realized_graphs import named
from compare_vertex_transfer import inputs
from decode_joint_commands import ARMS, SPEC
from draw_port_stream import checked
from local_choices import FROZEN
from plan_conditional_links import PILOT
from predict_stitch_program import digest, read
from repeat_typed_draw import restore
from repeat_typed_fit import SEED
from repeat_typed_grade import ALL
from train_typed_links import Slots, backbone, pool


def operation(code, value):
    if code not in range(7):
        raise ValueError("Invalid operation")
    if not code:
        return 0
    side = (code - 1) % 2
    if code < 3:
        return ["ease", side, min(0.5, max(0.0, math.expm1(value)))]
    return ["gather", side, min(3.0, max(1.1, math.exp(value)))]


def reconstruct(chosen, bank, starts, z):
    rings = {}
    endpoints = set()
    ops = {}
    for k, v, index in chosen:
        if len(k) == 1:
            rings[k[0]] = v
            continue
        labels = bank[index]
        lo = starts[index]
        predicted = labels[int(np.argmax(z[lo : lo + len(labels)]))]
        modal = max(labels, key=lambda x: x[2])
        for t, (i, j, flag) in enumerate(v):
            p, q = (k[0], i), (k[1], j)
            if p >= q or p in endpoints or q in endpoints or flag not in range(4):
                raise ValueError("Invalid occupied port")
            endpoints.update([p, q])
            x, y = (p, q) if flag < 2 else (q, p)
            ops[x, y, flag % 2] = tuple(
                operation(c[t], r[t]) for c, r, _ in (predicted, modal)
            )
    if {(p, i) for p, m in rings.items() for i, on in enumerate(m) if on} != endpoints:
        raise ValueError("Coverage mismatch")
    return {p: len(m) for p, m in rings.items()}, ops


def verify(dec, bank, starts, z, v):
    ids = dec.offsets[:-1] + np.asarray(v["picks"])
    choices = [
        (k, vocab[j], idx)
        for k, vocab, j, idx in zip(dec.keys, dec.vocab, v["picks"], ids, strict=True)
        if j
    ]
    sizes, ops = reconstruct(choices, bank, starts, z)
    obtained, edges = named(v)
    if sizes != obtained or len(ops) != len(edges) or set(ops) != set(edges):
        raise ValueError("Plan drift")
    if [(p, m) for p, m in zip(v["operations"], v["mode"], strict=True)] != [
        ops[e] for e in edges
    ]:
        raise ValueError("Wrong instruction at selected address")
    return ids, len(edges)


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = root / "command_choice"
    meta, files = inputs(src, "first" if first else "all", "decode_joint_commands")
    _, x, cfg = backbone(features, data, serial, plain, "val")
    fit = root / "typed_fit/all"
    m = read(fit / "done.json")
    if (
        len(x) != 500
        or meta["sources"] != list(FROZEN)
        or meta["paired"] != cfg["paired"]
        or digest(SPEC) != meta["plan"]
        or meta["fit"] != digest(fit / "done.json")
        or meta["extra"] != digest(root / "typed_repeats/all/done.json")
    ):
        raise ValueError("Wrong fit or plans")
    dec, bank, scores, _ = restore(root, data, plain, cfg, x)
    starts = np.cumsum([0] + [max(1, len(row)) for row in bank])[:-1]
    for k in ARMS:
        net = Slots(x.size(1), [range(j) for j in m["width"]])
        file = fit / (k + ".pt")
        if digest(file) != m["fits"][k]["hash"]:
            raise ValueError("Changed fit")
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        net.eval()
        z = torch.cat([net.net(x[:112]), net.net(x[112:])])
        scores[SEED, k] = (
            z.numpy(),
            pool(z, torch.tensor(m["parent"]), len(bank)).numpy(),
        )
    deltas = {}
    for k, (raw, pooled) in scores.items():
        p = np.logaddexp.reduceat(raw.astype(float), starts, axis=1)
        peak = np.maximum.reduceat(raw.astype(float), starts, axis=1)
        if not np.allclose(pooled, p, rtol=2e-7, atol=1e-6):
            raise ValueError("Mass drift")
        deltas[k] = peak - pooled
    count = seams = fail = 0
    for i in PILOT if first else range(1, 501):
        row = checked(src, files, i)
        for s in ALL:
            for k in ARMS:
                tag = (int(s), k)
                raw, pooled = scores[tag]
                selected = row["runs"][s][k]
                baseline = dec.offsets[:-1] + np.asarray(selected["base"]["picks"])
                for choice, v in selected.items():
                    if "actions" not in v:
                        fail += 1
                        continue
                    ids, n = verify(dec, bank, starts, raw[i - 1], v)
                    count += 1
                    seams += n
                    if choice == "base":
                        continue
                    z = pooled[i - 1].astype(float)
                    d = deltas[tag][(i - 1 + (250 if choice == "shift" else 0)) % 500]
                    loss = (z[baseline] - z[ids]).sum()
                    gain = (d[ids] - d[baseline]).sum()
                    if (
                        not np.allclose(v["trade"], [loss, gain], rtol=0, atol=1e-7)
                        or min(loss, gain - loss) < -1e-5
                    ):
                        raise ValueError("Wrong adjustment")
    if count + fail != 21 * (len(PILOT) if first else 500):
        raise ValueError("Missing plans")
    print("Verified plans", count, "stitch commands", seams, "rejections", fail)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
