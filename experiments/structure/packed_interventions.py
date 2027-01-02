"""Intervene on the discrete image scores without changing either fitted network."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import grade_packed_image as old

draw = old.draw
fit = draw.fit
grade = old.grade
store = old.store
STUDY = "packed_interventions"
SPEC = Path("docs/packed-image-interventions.md")
DRAW = "5ddef517c704201b30af7634f936f07ce3c6b95b3400c05166a8e6c86416ab8f"
GRADE = "ef880abcc66c7d45a6078106e097d50ddf823cb6b86f01397b4561031c94a913"
# Indices in Generator.forward. No numerical command or vertex score is substituted.
STAGES = {
    "count": (),
    "cuts": (3,),
    "roles": (4,),
    "both": (3, 4),
    "pairs": (3, 4, 10),
    "flips": (3, 4, 10, 5),
}
PAIRS = (
    ("cuts", "count"),
    ("roles", "count"),
    ("both", "cuts"),
    ("both", "roles"),
    ("pairs", "both"),
    ("flips", "pairs"),
)


def supply(target):
    sizes, seams = target
    lut = {k: i for i, k in enumerate(sizes)}
    links = [((lut[a], i), (lut[b], j), f, 0) for (a, i), (b, j), f in seams]
    ends, roles, mat, flags, _, _ = draw.codec.encode(list(sizes.values()), links)
    return {3: ends, 4: roles, 10: mat, 5: np.eye(2)[flags]}


def intervene(row, teacher, k):
    if any(row[j].shape != v.shape for j, v in teacher.items()):
        raise ValueError("Incompatible edge axes")
    return [teacher[j] if j in STAGES[k] else v for j, v in enumerate(row)]


def evaluate(items, sig, ref, x, models):
    aux, hist = items
    if hist["input"][draw.STUDY + "_count"] != sig[draw.STUDY + "_count"]:
        raise ValueError("Wrong parent")
    target = grade.structure(json.loads(ref["geometry_text"]))
    teacher = supply(target)
    count = torch.tensor([len(teacher[3])])
    truth = grade.rings(
        grade.annotated(target, truth=grade.expected(*grade.reference(ref))), True
    )
    out = {}
    for arm, model in models.items():
        row = [v[0].numpy() for v in model(x, count)]
        seen = {}
        for k in STAGES:
            v = draw.decode(intervene(row, teacher, k), arm == "program")
            if k == "count" and v != aux["outputs"][arm]:
                raise ValueError("Base prediction drift")
            # Commands and the discrete plan determine the structural scores.
            # Reuse parse results only for completely identical inputs.
            key = old.compact(v)
            if key not in seen:
                seen[key] = old.score(v, target, truth)
            score = seen[key]
            if k == "count" and score != hist["outputs"][arm + "_count"]:
                raise ValueError("Count score drift")
            if k in ("pairs", "flips") and score["pair"] != 1:
                raise ValueError("Missing partner")
            if k == "flips" and not (
                score["exact"] and score["oriented"] and score["signed_pair"] == 1
            ):
                raise ValueError("Incorrect signed target")
            out[arm + "_" + k] = {
                "score": score,
                "plan": v.get("plan", {"failure": v.get("failure")}),
            }
    return {**{k: hist[k] for k in ("group", "unseen", "novel")}, "outputs": out}


def tables(rows):
    totals = []
    pairs = []
    for g, n in grade.SIZES.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Lost rows")
        for arm in fit.ARMS:
            data = [
                {k: r["outputs"][arm + "_" + k]["score"] for k in STAGES} for r in seq
            ]
            for k in STAGES:
                totals.append(
                    {
                        "group": g,
                        "arm": arm,
                        "stage": k,
                        "n": n,
                        **{m: sum(v[k][m] for v in data) for m in old.BINARY},
                        **{
                            m + "_ppm": round(1e6 * sum(v[k][m] for v in data) / n)
                            for m in old.REAL
                        },
                    }
                )
            keys = [(a, b, m) for a, b in PAIRS for m in ("oriented", "full")]
            delta = [[v[a][m] - v[b][m] for a, b, m in keys] for v in data]
            stats = grade.cluster([r["group"] for r in seq], delta)
            for (a, b, m), d, t in zip(
                keys, zip(*delta, strict=True), stats, strict=True
            ):
                pairs.append(
                    {
                        "group": g,
                        "arm": arm,
                        "stage": a,
                        "control": b,
                        "metric": m,
                        "gain": d.count(1),
                        "loss": d.count(-1),
                        **{
                            j: t[j] for j in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    return {
        "packed_intervention_scores.csv": totals,
        "packed_intervention_pairs.csv": pairs,
    }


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
        "archives": {draw.STUDY + "_count": DRAW, old.STUDY: GRADE},
        "source": digest(root / old.STUDY / "protocol.json"),
        "helpers": grade.pred.dec.signature(tuple(prev["helpers"])),
    }
    if tag["helpers"] != prev["helpers"]:
        raise ValueError("Helper drift")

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
