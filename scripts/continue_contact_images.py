"""Extend ranked directed two-panel prefixes with one free greedy stream per seed."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import CLOSE, END, FREE, LIMIT, NEXT, OPEN, PAD, START, context
from beam_anonymous import mask
from beam_prefix import choices
from contact_vocabulary import contacts
from direct_gather_mode import finish
from draw_external_fronts import SAMPLE, N, images, roster
from fit_contact_images import METHODS
from predict_contact_order import SOURCES, restore
from predict_stitch_program import digest, read, record_json
from propose_contact_images import fitted
from score_anonymous_beam import shape
from seam_fragments import signature
from train_pair_readout import backbone

SELECTIONS = ("mean", "priority", "overlap")


@torch.no_grad()
def extend(net, x, starts):
    n = len(starts)
    if len(x) != n or net.training or any(len(s) > LIMIT for s in starts):
        raise ValueError("Bad inputs")
    img = net.image(x)
    prev = torch.full((n, 1), START, dtype=torch.long)
    forced = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(v, dtype=torch.long) for v in starts], batch_first=True
    )
    states = torch.zeros(n, 4, dtype=torch.long)
    total = torch.zeros(n)
    done = torch.zeros(n, dtype=torch.bool)
    memory = None
    history = []
    for step in range(LIMIT):
        h, memory = net.forward_plan(
            net.features(img, prev, states[:, None, :3]), memory
        )
        lp = net.next_event(h[:, 0]).log_softmax(-1)
        if not torch.isfinite(lp).all():
            raise ValueError("Nonfinite scores")
        lp[done, PAD] = 0
        lp.masked_fill_(~mask(states, done), -torch.inf)
        action = lp.argmax(-1)
        if step < forced.size(1):
            t = forced[:, step]
            action = torch.where(t == PAD, action, t)
        total += lp.gather(1, action[:, None]).squeeze(1)
        if not torch.isfinite(total).all():
            raise ValueError("Invalid seed")
        history.append(action)
        done |= action == END
        states[:, 0] += action == NEXT
        states[:, 1] += action >= FREE
        states[action == NEXT, 1] = 0
        states[:, 2] += (action >= OPEN) & (action < CLOSE)
        states[:, 2] -= (action >= CLOSE).long()
        states[:, 3] += action >= CLOSE
        prev = action[:, None]
        if done.all():
            break
    rows = []
    for p, h, s in zip(
        starts, torch.stack(history, 1).tolist(), total.tolist(), strict=True
    ):
        t = h[: h.index(END) + 1] if END in h else h
        if t[: len(p)] != list(p):
            raise ValueError("Changed contact seed")
        if t[-1] == END:
            context(t)
        rows.append({"actions": t, "logp": s, "ok": int(t[-1] == END)})
    return rows


def overlap(keys, top):
    a = set(keys)
    b = set(top)
    return 2 * len(a & b) / (len(a) + len(b)) if a or b else 0


def select(paths, menu):
    indices = [i for i in menu if paths[i]["ok"]]
    if not indices:
        return dict.fromkeys(SELECTIONS, None)

    def score(i):
        return paths[i]["logp"] / len(paths[i]["actions"])

    return {
        "mean": max(indices, key=score),
        "priority": indices[0],
        "overlap": max(
            indices, key=lambda i: (overlap(paths[i]["local"], menu), score(i))
        ),
    }


def augment(paths, ids):
    for r in paths:
        if not r["ok"]:
            continue
        keys = sorted(set(k for k, w in contacts(shape(r["actions"]))))
        r["local"] = [ids.get(k, -1 - i) for i, k in enumerate(keys)]


def run(features, data, serial, plain, weights, fit, old, pred, out, first):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    models, proof = restore(weights, plain, x, cfg, False)
    net = models["contact"]
    _, _, v = fitted(fit)
    ids = {bytes.fromhex(k): j for j, k in enumerate(v["keys"])}
    seeds = [list(bytes.fromhex(w)) for w in v["prefix"]]
    a, b = [read(d / "protocol.json") for d in (old, pred)]
    pa, pb = [read(d / "all/done.json") for d in (old, pred)]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or a["fit"] != proof
        or b["fit"] != digest(fit / "all/done.json")
        or b["old"] != digest(old / "all/done.json")
        or a["paired"] != cfg["paired"]
        or b["paired"] != cfg["paired"]
        or pa["source"] != digest(old / "protocol.json")
        or pb["source"] != digest(pred / "protocol.json")
        or a["helpers"] != signature(a["helpers"])
        or b["helpers"] != signature(b["helpers"])
        or b["code"] != digest(Path(__file__).with_name("propose_contact_images.py"))
    ):
        raise ValueError("Wrong archives")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "propose_contact_images",
                    "contact_vocabulary",
                    "score_anonymous_beam",
                    "train_pair_readout",
                    "beam_anonymous",
                    "predict_contact_order",
                    "draw_external_fronts",
                    "beam_prefix",
                )
            ),
            "pred": digest(pred / "all/done.json"),
            "old": digest(old / "all/done.json"),
            "paired": cfg["paired"],
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Changed pilot")
    cases = roster()
    saved = {}
    state = torch.load(plain / "final.pt", map_location="cpu", weights_only=True)
    for arm in SOURCES:
        step = 8 if arm == "internal" else N
        for start in range(0, step if first else N * SAMPLE, step):
            if arm == "internal":
                img = x[start : start + step]
                hashes = [None] * step
            else:
                hashes, keep, img = images(
                    cases[start : start + step], state, arm == "foreground"
                )
                if len(keep) != step:
                    raise ValueError("Changed input")
            batch = []
            tasks = []
            for j, h in enumerate(hashes):
                i = j + start + 1
                name = f"{arm}_{i:03d}.json"
                if (
                    digest(pred / name) != pb["files"][name]
                    or digest(old / name) != pa["files"][name]
                ):
                    raise ValueError("Changed row")
                r = read(pred / name)
                prev = read(old / name)
                if (
                    not r["image"] == h == prev["image"]
                    or r["rank"] != i
                    or prev["rank"] != i
                ):
                    raise ValueError("Unpaired")
                menu = {m: r["picks"][m][:8] for m in METHODS}
                tasks.extend(
                    (j, k) for k in sorted({k for q in menu.values() for k in q})
                )
                native = prev["contact"]["beam"]
                if choices(native)["mean"] != prev["contact"]["pick"]:
                    raise ValueError("Changed baseline")
                batch.append(
                    {
                        "rank": i,
                        "input": arm,
                        "source": stamp,
                        "menu": menu,
                        "paths": {},
                        "baseline": native,
                    }
                )
            paths = extend(
                net, img[[i for i, k in tasks]], [seeds[k] for i, k in tasks]
            )
            augment(paths, ids)
            for (j, k), path in zip(tasks, paths, strict=True):
                if path["ok"] and k not in path["local"]:
                    raise ValueError("Generated graph lost starting contact")
                batch[j]["paths"][str(k)] = path
            for j, row in enumerate(batch):
                opts = {int(k): v for k, v in row["paths"].items()}
                row["selected"] = {
                    m: select(opts, menu) for m, menu in row["menu"].items()
                }
                name = f"{arm}_{row['rank']:03d}.json"
                f = out / name
                if not first and start == 0:
                    if digest(f) != pilot["files"][name] or read(f) != row:
                        raise ValueError("Changed pilot")
                else:
                    record_json(f, row)
                saved[name] = digest(f)
            print(arm, start + step, flush=True)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "weights",
        "fit",
        "old",
        "pred",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
