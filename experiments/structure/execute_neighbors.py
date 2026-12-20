"""Reassign stitches on sealed image-only graphs before evaluating known masks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_realized_graphs import named
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import assist_join_counts as aid
from experiments.structure import decode_neighbors as dec
from experiments.structure import evaluate_walk as base
from experiments.structure import execute_join_counts as draw
from experiments.structure import sewn_neighbors as model
from sewable.gen.stitch_program import compact

FIT = "f2f2423e07e7530a69bfe2647368fd61cd8d0f18d5217d9d544bb527e76432bd"
PREV = "bfa07aa7b12007245d21b565a8fa991318fd226e329b7a267165c60b97f29b5f"
ASSIST = "2c99fd285b1abeecce25b9a70ccb5f8d236c71348b33bcf479af2b4035b9e173"
STUDY = "neighbor_test"


def protocol(paired):
    return {
        "code": digest(Path(__file__)),
        "decoder": digest(Path(dec.__file__)),
        "train": digest(Path(model.__file__)),
        "spec": digest(model.SPEC),
        "source": draw.protocol(paired),
        "fit": FIT,
        "predictions": PREV,
        "assistance": ASSIST,
        "assisted_code": digest(Path(aid.__file__)),
    }


def check(path, receipt):
    if digest(path / "all/done.json") != receipt:
        raise ValueError("Changed archive")
    return read(path / "all/done.json")["files"]


def replay(p, problem):
    a = problem.a
    sizes = named(p)[0]
    present = np.zeros(a.width)
    for name, start, _ in a.slots:
        present[start : start + sizes.get(name, 0)] = 1
    occ = np.isin(problem.ids, p["ids"])
    if occ.sum() != len(p["ids"]):
        raise ValueError("Lost incumbent")
    raw = float(problem.base @ np.r_[present, occ])
    replay = problem.solve("base")
    if "raw" not in replay or abs(replay["raw"] - raw) > 1e-5:
        raise ValueError("Changed base optimum")
    return {"raw": raw, "ids": p["ids"]}


@torch.no_grad()
def execute(features, data, serial, plain, root, paired, ids, assisted):
    x, files, _meta, fits, _ = draw.prev.workspace(
        features, data, serial, plain, root, paired
    )
    a = model.vocabulary(root)
    path = root / model.STUDY
    rec = read(path / "all/done.json")
    if (
        digest(path / "all/done.json") != FIT
        or digest(path / "all/table.json") != rec["table"]
        or rec["source"] != digest(path / "protocol.json")
        or read(path / "protocol.json")["code"] != digest(Path(model.__file__))
    ):
        raise ValueError("Changed transition prior")
    prior = dec.Prior(a, read(path / "all/table.json"))
    state, z = draw.load_model(
        draw.atom.Edges(x.size(1), a),
        root / draw.atom.STUDY / "all/free.pt",
        fits["fits"]["free"]["weights"],
        x,
    )
    links = a.scores(z)[0].numpy().astype(float)
    archive = root / draw.STUDY / "execute"
    old = check(archive, PREV)
    if assisted:
        masks = root / aid.STUDY
        maskfiles = check(masks, ASSIST)
        grades = check(root / draw.STUDY / "grade", aid.RECEIPT)
    for i in ids:
        j = i - 1
        e = checked(archive, old, i)
        if e["input"] != files[f"case_{i:03d}.json"]:
            raise ValueError("Wrong image")
        p = e["plans"]["predicted"]
        if assisted:
            r = checked(masks, maskfiles, i)
            if r["input"] != grades[f"case_{i:03d}.json"]:
                raise ValueError("Wrong reference")
            p = r["plans"]["mask"]
        graph = named(p)
        problem = dec.Problem(prior, graph, state[j].numpy(), links[j], assisted)
        incumbent = replay(p, problem)
        plans = {}
        for m in model.MODES:
            v = problem.solve(m, incumbent)
            if "actions" in v:
                if v["score"] < incumbent["raw"] + prior.score(m, p["ids"]) - 1e-5:
                    raise ValueError("Worse than input")
                v.update(
                    draw.old.attach(
                        a, v.pop("choice"), v["actions"], v["ids"], z[j].numpy(), False
                    )
                )
                k = 5 if assisted else 3
                if aid.compare(named(v))[:k] != aid.compare(graph)[:k]:
                    raise ValueError("Changed controlled fields")
            plans[m] = v
        yield {"rank": i, "input": e["input"], "plans": plans, "base": incumbent["raw"]}


def run(features, data, serial, plain, root, paired, first, assisted):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    stage = "assisted" if assisted else "execute"
    out = root / STUDY / stage
    out.mkdir(exist_ok=True, parents=True)
    ids = PILOT if first else range(1, 501)
    part = "first" if first else "all"
    stamp = protocol(paired)
    if assisted:
        blind = root / STUDY / "execute"
        base.check(blind, "all")
        if read(blind / "protocol.json") != stamp:
            raise ValueError("Blind run required")
        stamp["blind"] = digest(blind / "all/done.json")
    stream = execute(features, data, serial, plain, root, paired, ids, assisted)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")

    source = digest(out / "protocol.json")
    saved = {}

    for i, r in zip(ids, stream, strict=True):
        if i != r["rank"]:
            raise ValueError("Missing rank")
        if i % 100 == 0:
            print(stage, i, flush=True)
        obj = json.loads(compact({**r, "source": source}))
        p = out / f"case_{i:03d}.json"
        if not first and i in PILOT:
            if read(p) != obj:
                raise ValueError("Drift at rank " + str(i))
        else:
            record_json(p, obj)
        saved[p.name] = digest(p)
    finish(out, part, saved, {})
    print(stage, part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--assisted", action="store_true")
    run(**vars(p.parse_args()))
