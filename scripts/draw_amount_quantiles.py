"""Couple identical gather quantile sets across stitches before panel closure."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_amount_text import directed
from draw_panel_vectors import proposals
from draw_port_stream import checked
from intervene_contact_amount import pattern
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load
from train_signed_feed import HIGH, LOW, K, decode
from train_signed_feed import load as reader

from sewable.gen.stitch_program import compact

BASE = ("learned",)
LEVELS = (1, 3, 7, 9)
LISTS = {m: ("learned", *(m + str(i) for i in LEVELS)) for m in ("aligned", "shuffled")}
CTX = None


def permutation(rank, j):
    def key(i):
        return hashlib.sha256(f"1212/{rank}/{j}/{i}".encode()).digest()

    return sorted(range(4), key=key)


def menus(out, codes, rank):
    if decode(out)[0] != codes:
        raise ValueError("Median drift")
    cdf = out[1].double().softmax(2).cumsum(2)
    rules = {k: [] for seq in LISTS.values() for k in seq}
    rules["learned"] = codes
    for j, c in enumerate(codes):
        options = []
        for q in LEVELS:
            z = 0
            if c:
                k = min(K - 1, int((cdf[j, c[1]] < q / 10).sum()))
                ratio = 1 / (1 - LOW - k * (HIGH - LOW) / (K - 1))
                z = [*c[:2], min(3.0, max(1.1, ratio))]
            options.append(z)
        for group, order in (("aligned", range(4)), ("shuffled", permutation(rank, j))):
            for m, k in zip(LISTS[group][1:], order, strict=True):
                rules[m].append(options[k])
    return rules


def select(rules, lengths):
    def error(codes):
        return sum(
            abs(ab[c[1]] / c[2] - ab[1 - c[1]])
            for c, ab in zip(codes, lengths, strict=True)
            if c
        )

    costs = {m: error(c) for m, c in rules.items()}
    return {g: min(names, key=costs.__getitem__) for g, names in LISTS.items()}, costs


@torch.no_grad()
def predict(job):
    row, stamp, h = job
    e = row["entry"]
    net, x, cls, vec, nets = CTX
    i = row["rank"]
    r = {"rank": i, "source": stamp, "input": h, "status": e["status"]}
    if e["status"] != "ok":
        return r
    t = row["beam"][row["pick"]]["actions"]
    img = x[i - 1 : i]
    feat = directed(net, img, t, cls)
    if len(feat) != len(e["rules"]["learned"]):
        raise ValueError("Changed plan")
    rules = menus(nets(feat), e["rules"]["learned"], i)
    free = e["drafts"]["free"]
    if free["status"] != "ok":
        raise ValueError("Missing free draft")
    p = pattern(free)
    lengths = [
        [p.edge(tuple(a)).length(), p.edge(tuple(b)).length()]
        for a, b, _ in free["geometry"]["stitches"]
    ]
    picks, costs = select(rules, lengths)
    entries = {}
    owners = {}
    cache = {compact(e["rules"][m]): m for m in BASE[::-1]}
    if i <= 120:
        replay = proposals(net, img, t, vec, cls, e["raw"], e["rules"]["learned"])[
            "late"
        ]
        if (
            json.loads(compact(replay["drawing"]))
            != e["drafts"][e["owners"]["learned"]]
        ):
            raise ValueError("Closure drift")
    for m in rules:
        codes = rules[m]
        owners[m] = cache.setdefault(compact(codes), m)
        if owners[m] != m:
            continue
        p = proposals(net, img, t, vec, cls, e["raw"], codes)["late"]
        if json.loads(compact(p["vectors"])) != e["vectors"]:
            raise ValueError("Changed vectors")
        d = p["drawing"]
        if d["status"] == "ok":
            if compact(d["geometry"]["stitches"]) != compact(
                e["raw"]["geometry"]["stitches"]
            ):
                raise ValueError("Changed stitches")
            step = solve(d, {"independent": codes})["independent"]
        else:
            step = {"status": "generation_rejected"}
        entries[m] = {"draft": d, "step": step}
    return dict(
        **r, rules=rules, picks=picks, costs=costs, owners=owners, entries=entries
    )


def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    weights,
    models,
    draw,
    out,
    first,
    workers,
):
    global CTX
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    vec, small = load(weights, cfg, plain, relations, fit)
    nets = reader(models, cfg, plain, relations)["separate"]
    src = read(draw / "all/done.json")
    meta = read(draw / "protocol.json")
    if (
        small
        or cfg["pilot"]
        or not 1 <= workers <= 3
        or not out.resolve().is_relative_to(Path.home().resolve())
        or meta["paired"] != cfg["paired"]
        or meta["helpers"] != signature(meta["helpers"])
        or meta["weights"][4] != digest(models / "done.json")
        or meta["weights"][:4]
        != [digest(d / "done.json") for d in (plain, relations, fit, weights)]
        or src["source"] != digest(draw / "protocol.json")
    ):
        raise ValueError("Study drift")
    CTX = net, x, heads(relations, plain, cfg), vec, nets
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(draw / "all/done.json"),
            "models": digest(models / "done.json"),
            "helpers": signature(
                (
                    "intervene_contact_amount",
                    "draw_amount_text",
                    "predict_receiver",
                    "draw_panel_vectors",
                    "train_signed_feed",
                    "train_panel_vectors",
                    "draw_role_amount",
                    "train_pair_readout",
                    "train_stitch_vertex",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    jobs = []
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot drift")
    for i in range(113, 121 if first else 501):
        row = checked(draw, src["files"], i)
        name = f"case_{i:03d}.json"
        if not first and i <= 120:
            if checked(out, pilot["files"], i)["input"] != src["files"][name]:
                raise ValueError("Pilot drift")
            files[name] = pilot["files"][name]
        else:
            jobs.append((row, stamp, src["files"][name]))
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("fork")
    ) as pool:
        for r in pool.map(predict, jobs):
            name = f"case_{r['rank']:03d}.json"
            record_json(out / name, json.loads(compact(r)))
            files[name] = digest(out / name)
            if r["rank"] % 8 == 0:
                print(r["rank"], flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "weights",
        "models",
        "draw",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    run(**vars(ap.parse_args()))
