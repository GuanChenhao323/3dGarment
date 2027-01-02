"""Hold predicted coordinates and operations fixed and change only reversal bits."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import packed_interventions as prior
from sewable.core import pattern

old = prior.old
draw = old.draw
fit = draw.fit
grade = old.grade
store = old.store
SPEC = Path("docs/packed-flip-study.md")
STUDY = "packed_flip_control"
DRAW = prior.DRAW
GRADE = prior.GRADE
INPUT = "7fd7b7144866ec18c8c4e78ab5d05226d67a71ec86713928a70f738517cb5e22"
INJECTED = "4d25a21d47fa8832afc377ff2c99397f85749d9eb64ed1132ce4e8f7dbb0823d"
MODES = ("head", "one", "placement")
LEVELS = ("oriented", "full")


def flags(drawing):
    p, _, _ = old.parse_output(old.compact(drawing), "geometry")
    original = [(tuple(a), tuple(b), int(f)) for a, b, f in drawing["stitches"]]
    if [(s.a, s.b, int(s.flip)) for s in p.stitches] != original:
        raise ValueError("Changed operand order")
    if pattern.derive_flips_from_placement(p) != len(original):
        raise ValueError("Missing placements")
    return [int(s.flip) for s in p.stitches]


def compare(entry, base, target, truth):
    data = grade.named(entry["plan"])
    ops = entry["plan"]["operations"]
    pred = old.addresses(data)
    ref = old.addresses(target)
    common = len(pred["pair"] & ref["pair"])
    flips = [f for a, b, f in data[1]]
    repl = flags(entry["drawing"])
    result = {}
    for mode, values in zip(MODES, (flips, [1] * len(flips), repl), strict=True):
        d = data[0], [(a, b, f) for (a, b, _), f in zip(data[1], values, strict=True)]
        adr = old.addresses(d)
        if adr["pair"] != pred["pair"]:
            raise ValueError("Moved seams")
        level = (
            grade.match(grade.rings(grade.annotated(d, ops=ops), True), truth)
            if base["sewn_order"]
            else 0
        )
        counts = {"oriented": int(level > 0), "full": int(level == 4)}
        if mode == "head" and any(counts[k] != base[k] for k in LEVELS):
            raise ValueError("Changed baseline")
        result[mode] = {
            **counts,
            "predicted": len(flips),
            "target": len(ref["pair"]),
            "common": common,
            "correct": len(adr["signed_pair"] & ref["signed_pair"]),
            "changes": sum(a != b for a, b in zip(flips, values, strict=True)),
        }
    return {"placement": repl, "scores": result}


def evaluate(items, sig, ref, x, models):
    blind, hist, forced = items
    if (
        hist["input"][draw.STUDY] != sig[draw.STUDY]
        or forced["input"][old.STUDY] != sig[old.STUDY]
    ):
        raise ValueError("Different cases")
    target = grade.structure(json.loads(ref["geometry_text"]))
    truth = grade.rings(
        grade.annotated(target, truth=grade.expected(*grade.reference(ref))), True
    )
    teacher = prior.supply(target)
    count = torch.tensor([len(teacher[3])])
    outputs = {}
    for arm, model in models.items():
        outputs[arm + "_blind"] = compare(
            blind["outputs"][arm], hist["outputs"][arm], target, truth
        )
        row = [v[0].numpy() for v in model(x, count)]
        v = draw.decode(prior.intervene(row, teacher, "pairs"), arm == "program")
        anchor = forced["outputs"][arm + "_pairs"]
        if v["plan"] != anchor["plan"]:
            raise ValueError("Pair drift")
        outputs[arm + "_pairs"] = compare(v, anchor["score"], target, truth)
    return {**{k: hist[k] for k in ("unseen", "novel")}, "outputs": outputs}


def tables(rows):
    out = []
    for g, n in grade.SIZES.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Group drift")
        for arm in fit.ARMS:
            for source in ("blind", "pairs"):
                data = [r["outputs"][arm + "_" + source]["scores"] for r in seq]
                for mode in MODES:
                    row = {
                        "group": g,
                        "arm": arm,
                        "source": source,
                        "mode": mode,
                        "n": n,
                        **{k: sum(v[mode][k] for v in data) for k in data[0][mode]},
                    }
                    for m in LEVELS:
                        d = [v[mode][m] - v["head"][m] for v in data]
                        row["gain_" + m] = d.count(1)
                        row["loss_" + m] = d.count(-1)
                    out.append(row)
    return {"packed_flip_scores.csv": out}


@torch.no_grad()
def run(
    features, data, serial, plain, paired, root, tower, cells, refs, full, published
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, _, cfg = fit.reg.backbone(features, data, serial, plain, "val")
    aux = read(root / (draw.STUDY + "_count") / "protocol.json")
    prev = read(root / old.STUDY / "protocol.json")
    if not (
        prev["code"] == digest(Path(old.__file__))
        and prev["refs"] == digest(refs)
        and cfg["paired"] == prev["paired"] == digest(paired / "paired.json")
        and aux["code"] == digest(Path(draw.__file__))
        and aux["training"] == digest(Path(fit.__file__))
        and prev["archives"][draw.STUDY + "_count"] == DRAW
    ):
        raise ValueError("Parent drift")
    _, parent = fit.prior.inventory(root, "all")
    state = {}
    for k in ("mean", "std"):
        path = root / "regional_fit/all" / (k + ".npy")
        if digest(path) != parent["state"][k]:
            raise ValueError("Normalization drift")
        state[k] = np.load(path, allow_pickle=False)
    x, _ = fit.reg.visual(features, tower, cells, "val", 500, state)
    models = {
        arm: draw.load(
            root,
            arm,
            aux["receipts"][arm],
            fit.protocol(root, features, tower, cells, cfg, data, arm),
        )
        for arm in fit.ARMS
    }
    pop = list(grade.cohort(paired, refs))
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": {draw.STUDY: INPUT, old.STUDY: GRADE, prior.STUDY: INJECTED},
        "prior": digest(Path(prior.__file__)),
        "geometry": digest(Path(pattern.__file__)),
        "source": digest(root / old.STUDY / "protocol.json"),
        "helpers": grade.pred.dec.signature(tuple(prev["helpers"])),
    }
    if tag["helpers"] != prev["helpers"]:
        raise ValueError("Helper drift")

    if (
        read(root / prior.STUDY / "protocol.json")["code"] != tag["prior"]
        or prev["archives"][draw.STUDY] != INPUT
    ):
        raise ValueError("Wrong inputs")

    def process(i, items, sig):
        return evaluate(items, sig, pop[i - 1], x[i - 1 : i], models)

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (*fit.height.ARGS, "refs"):
        p.add_argument(k, type=Path)
    for k in ("--full", "--published"):
        p.add_argument(k, action="store_true")
    run(**vars(p.parse_args()))
