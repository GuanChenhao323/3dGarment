"""Fit a private program bank and vote on held-out generated stitch graphs."""

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
import paired_program_peers as peers
from audit_stitch_novelty import records
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve
from seam_fragments import signature

from experiments.structure import parallel_commands as prior
from sewable.gen.train import target_of

store = prior.store
src = prior.src
STUDY = "program_vote"
SPEC = Path("docs/program-vote.md")
MODES = ("marginal", "sum", "whole")


def key(g):
    return hashlib.sha256(peers.graph(g).encode()).hexdigest()


def ordered(g):
    return sorted(prior.pair(a, b) for a, b, _ in g["stitches"])


def lengths(g):
    by = {p["name"]: p for p in g["panels"]}
    result = [[float(curve(by[p], i).length()) for p, i in pair] for pair in ordered(g)]
    if not np.all(np.isfinite(result)) or np.any(np.asarray(result) < 0):
        raise ValueError("Invalid arc")
    return result


def encode(g):
    cmds = peers.expand(
        {k: v for k, v in g.items() if k != "relations"}, g["relations"]
    )
    labels = []
    for op in sorted(cmds, key=lambda x: prior.pair(*x[1:3])):
        _, b = prior.pair(*op[1:3])
        if op[0] == "seam_equal":
            labels.append([0, 0])
        else:
            labels.append(
                [(1 if op[0] == "ease" else 3) + int(tuple(op[1]) == b), op[3]]
            )
    return labels


def decode(g, labels):
    ops = []
    for (a, b), (kind, value) in zip(ordered(g), labels, strict=True):
        if kind == 0:
            ops.append(["seam_equal", list(a), list(b)])
        else:
            if kind in (2, 4):
                a, b = b, a
            ops.append(["ease" if kind <= 2 else "gather", list(a), list(b), value])
    return peers.rebind(g, ops)


def bank_config(data):
    h = digest(data / "program.train.jsonl")
    cfg = read(data / "paired.json")
    if cfg["train"]["program"]["sha256"] != h or cfg["sizes"] != {
        "train": 10000,
        "val": 500,
    }:
        raise ValueError("Different fit data")
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "train": h,
        "paired": digest(data / "paired.json"),
        "helpers": signature(
            (
                "probe_mate_length",
                "paired_program_peers",
                "compare_visible_repairs",
                "audit_stitch_novelty",
            )
        ),
        "codec": digest(Path("sewable/gen/stitch_program.py")),
    }


def fit(root, val, full):
    store.old.private(root)
    data = val.parent / "paired"
    cfg = bank_config(data)
    dst = root / (STUDY + "_bank")
    dst.mkdir(exist_ok=True)
    record_json(dst / "protocol.json", cfg)
    val_ids = {r["design_id"] for r in read(val / "inputs.json")["cases"]}
    n = 10000 if full else 128
    if full:
        first = read(dst / "first.json")
    rows = []
    ids = set()
    for i, r in enumerate(islice(records(data / "program.train.jsonl"), n), 1):
        if r["split"] != "train" or r["design_id"] in val_ids or r["task"] != "img2pat":
            raise ValueError("Split drift")
        ids.add(r["design_id"])
        g = json.loads(target_of(r))
        labels = encode(g)
        if i <= 128:
            obj = {k: v for k, v in g.items() if k != "relations"}
            if peers.pack(obj, decode(obj, labels)) != g["relations"]:
                raise ValueError("Donor drift")
        rows.append([key(g), lengths(g), labels])
        if i % 2000 == 0:
            print(i, flush=True)
    if len(rows) != n or len(val_ids) != 500 or (full and rows[:128] != first):
        raise ValueError("Invalid training bank")
    if full and sum(len(y) for _, _, y in rows) != 301662:
        raise ValueError("Different training seam count")
    path = dst / ("bank.json" if full else "first.json")
    record_json(path, rows)
    print("fit", n, len(ids), digest(path), flush=True)
    if full:
        record_json(
            dst / "done.json",
            {
                "code": digest(dst / "protocol.json"),
                "bank": digest(path),
                "first": digest(dst / "first.json"),
            },
        )


def load_bank(root, data):
    d = root / (STUDY + "_bank")
    seal = read(d / "done.json")
    if seal != {
        "code": digest(d / "protocol.json"),
        "first": digest(d / "first.json"),
        "bank": digest(d / "bank.json"),
    } or read(d / "protocol.json") != bank_config(data):
        raise ValueError("Training inputs")
    bank = defaultdict(list)
    for idx, (k, x, y) in enumerate(read(d / "bank.json"), 1):
        bank[k].append((idx, x, y))
    return bank, digest(d / "done.json")


def agreement(y, x):
    # Axis 0 is the proposed program and axis 1 the training design.
    roles = y[:, :, 0].astype(int)
    amounts = y[:, :, 1]
    receiver = np.where((roles == 1) | (roles == 3), x[:, :, 1], x[:, :, 0])
    scales = np.where(roles >= 3, amounts, 1 + amounts)
    error = (
        np.abs(amounts[:, None, :] - amounts[None, :, :])
        * receiver[None, :, :]
        / scales[None, :, :]
    )
    hits = (roles[:, None, :] == roles[None, :, :]) & (error <= 3)
    if not hits.diagonal(axis1=0, axis2=1).all():
        raise ValueError("Missing diagonal")
    return hits


def vote(pool, query):
    x = np.asarray([v[1] for v in pool], dtype=float)
    err = np.log(np.maximum(1, x)) - np.log(np.maximum(1, query))
    order = np.argsort(np.mean(err**2, axis=(1, 2)), kind="stable")[:32]
    ys = [pool[int(i)][2] for i in order]
    hit = agreement(np.asarray(ys, dtype=float), x[order])
    per = hit.sum(axis=1)
    marginal = per.argmax(axis=0)
    sums = per.sum(axis=1)
    joint = hit.all(axis=2).sum(axis=1)
    additive = int(sums.argmax())
    whole = max(range(len(order)), key=lambda j: (joint[j], sums[j]))
    choices = {
        "marginal": [ys[int(i)][s] for s, i in enumerate(marginal)],
        "sum": ys[additive],
        "whole": ys[whole],
    }
    info = {
        "selected": [pool[int(i)][0] for i in order],
        "sum": additive,
        "whole": whole,
        "distinct": len({src.compact(y) for y in ys}),
        "max_support": int(joint[whole]),
        "sum_support": int(joint[additive]),
    }
    return choices, info


def project(text, item, bank):
    if "invalid" in item:
        return None
    g = json.loads(text)
    pool = bank.get(key(g), []) if g["stitches"] else []
    r = {"support": len(pool), "owners": {}, "solutions": {}, "changed": {}}
    orig = prior.unwrap(item, "procedure")["operations"]
    solutions = {peers.canonical(orig): "lookup"}
    if pool:
        chosen, r["info"] = vote(pool, lengths(g))
    p = None
    for m in MODES:
        ops = decode(g, chosen[m]) if pool else orig
        r["changed"][m] = sum(
            peers.canonical([a]) != peers.canonical([b])
            for a, b in zip(orig, ops, strict=True)
        )
        h = peers.canonical(ops)
        if h not in solutions:
            if p is None:
                p = src.parse_output(text, "geometry")[0]
            r["solutions"][m] = peers.solve(p, ops)
            solutions[h] = m
        r["owners"][m] = solutions[h]
    return r


def run(root, val, adr, full, published, train):
    if train:
        if published:
            raise ValueError("Training is separate")
        return fit(root, val, full)
    data = val.parent / "paired"
    bank, h = load_bank(root, data)
    path = adr / "inputs/generated"
    script, expected = src.SOURCES["draw8"]
    meta, files = src.inputs(path, "all", script)
    cases, texts, source = src.answers(data, val, False)
    if not (
        digest(path / "all/done.json") == expected
        and meta["paired"] == digest(data / "paired.json")
        and read(path / "all_source.json") == {"source": source}
        and digest(path / "all_source.json") == files["all_source.json"]
    ):
        raise ValueError("Draft inputs")
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "archives": {},
        "draw": expected,
        "source": source,
        "bank": h,
        "module": digest(Path(prior.__file__)),
        "helpers": signature(
            (
                "paired8_transfer",
                "project_stitch_addresses",
                "paired_program_peers",
                "solve_local_seam_graph",
                "score_stitch_program",
            )
        ),
    }

    def process(i, items, sig):
        d = src.archive(path, files, i)
        if d["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Unpaired drawing")
        return {
            "draw": files[f"case_{i:03d}.json"],
            "result": project(
                texts["geometry"][i - 1], d["drawings"]["geometry"], bank
            ),
        }

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr"):
        cli.add_argument(k, type=Path)
    for k in ("train", "full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
