"""Locate exact named losses as the source lists grow. No changes to the blind four-row proposals."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated
from predict_stitch_program import digest, read

from experiments.structure import grade_source_plans as grade

pred = grade.pred
model = pred.model
STUDY = "source_list_depth"
DRAWS = "9151d5976e9d4424b4ea1ef6bcdaf6acff0b7585498872507cd6dc8487ea5f1a"
BUDGETS = (2, 4, 8, 16, 32, 64)
STAGES = ("panels", "structure", "role", "shared", "copy", "median")


def lists(matrix, scores, width):
    groups = np.repeat(np.arange(len(width)), width)
    starts = np.cumsum([0, *width])[:-1]
    left = np.exp(scores - np.maximum.reduceat(scores, starts)[groups])
    left /= np.add.reduceat(left, starts)[groups]
    greedy = []
    for j in range(max(BUDGETS)):
        v = matrix @ left
        if j == 0:
            top = np.argsort(-v, kind="stable")[: max(BUDGETS)].tolist()
        v[greedy] = -np.inf
        i = int(v.argmax())
        greedy.append(i)
        left[matrix[i].indices] = 0.0
    return {"greedy": greedy, "top": top}


def first_hit(sources, options):
    # 65 marks failure even with all 64. Empty stages impose no constraint.
    return max(
        (
            next((j for j, i in enumerate(sources, 1) if (1 << i) & bits), 65)
            for bits in options
        ),
        default=0,
    )


def evaluate(lib, ctx, raw, i, ref, items, sig):
    new, base, old = items
    if (
        new["input"][pred.STUDY] != sig[pred.STUDY]
        or new["input"][grade.capacity.STUDY] != sig[grade.capacity.STUDY]
    ):
        raise ValueError("Changed parent")
    if not new["novel"]:
        return {"novel": 0}
    raw_layout = model.reference_layout(json.loads(ref["geometry_text"]))
    labels = annotated(
        model.structure(json.loads(ref["geometry_text"])),
        truth=model.expected(*model.reference(ref)),
    )[1]
    masks = {key: [] for key in STAGES}
    for k, v in raw_layout.items():
        req = [labels[k[0], j][2] for j, _, _ in v] if len(k) == 2 else []
        z, _ = model.support(lib[1].get((k, model.norm(k, v)), ()), k, req)
        for policy in model.LEVEL:
            masks[policy].append(z[policy])
        if len(k) == 1:
            masks["panels"].append(z["structure"])
    out = {}
    for arm, src in lists(ctx.matrix, raw[i - 1], ctx.width).items():
        if [t + 1 for t in src[:4]] != base["choices"][arm]:
            raise ValueError("Changed selected prefix")
        depth = {key: first_hit(src, v) for key, v in masks.items()}
        for policy in model.LEVEL:
            if (depth[policy] <= 4) != (policy in new["support"][arm]):
                raise ValueError("Changed capacity")
        out[arm] = {"sources": [t + 1 for t in src], "depth": depth}
    return {"novel": 1, "possible": int(bool(old["result"]["shared"])), "lists": out}


def tables(rows):
    seq = [r for r in rows if r["novel"]]
    possible = [r for r in seq if r["possible"]]
    if len(seq) != 42 or len(possible) != 29:
        raise ValueError("Changed group")
    output = []
    for label, group in (("novel", seq), ("supported", possible)):
        for arm in ("greedy", "top"):
            for budget in BUDGETS:
                z = {
                    j: sum(r["lists"][arm]["depth"][j] <= budget for r in group)
                    for j in STAGES
                }
                output.append(
                    {
                        "group": label,
                        "arm": arm,
                        "k": budget,
                        "n": len(group),
                        **z,
                        "no_panel": len(group) - z["panels"],
                        "no_links": z["panels"] - z["structure"],
                        "no_role": z["structure"] - z["role"],
                        "no_scale": z["role"] - z["shared"],
                    }
                )
    return {"source_list_depth.csv": output}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    paired,
    root,
    tower,
    cells,
    refs,
    archive,
    full,
    published,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p = read(root / grade.STUDY / "protocol.json")
    if (
        p["refs"] != digest(refs)
        or p["code"] != digest(Path(grade.__file__))
        or p["archives"][pred.STUDY] != DRAWS
    ):
        raise ValueError("Different scores")
    meta, scores, h = pred.base.load_bank(
        root, features, data, serial, plain, tower, cells, pred.ctrl.PARENT
    )
    if h != p["paired"] or h != digest(paired / "paired.json"):
        raise ValueError("Changed training data")
    lib = model.training(
        data, paired, meta, h, read(root / "height_fit/all/done.json")["bands"]
    )
    ctx = pred.Context(lib, meta)
    raw = scores["height"][0].astype(float)
    pop = pred.store.old.cohort(paired, refs)
    tag = {
        "archives": {
            grade.STUDY: archive,
            pred.STUDY: DRAWS,
            grade.capacity.STUDY: grade.SUPPORT,
        },
        "code": digest(Path(__file__)),
        "grade": digest(root / grade.STUDY / "protocol.json"),
        "prediction": digest(Path(pred.__file__)),
        "model": digest(Path(model.__file__)),
    }

    def process(i, items, sig):
        return evaluate(lib, ctx, raw, i, pop[i - 1], items, sig)

    if full:
        pred.store.old.base.check(root / STUDY, "first")
    else:
        idx = {k: pred.store.old.bind(root / k, v) for k, v in tag["archives"].items()}
        count = 0
        for i in range(1, 501):
            items = [pred.store.old.checked(root / k, v, i) for k, v in idx.items()]
            if items[0]["novel"]:
                process(i, items, {k: v[f"case_{i:03d}.json"] for k, v in idx.items()})
                count += 1
                if count == 4:
                    break
    pred.store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (*pred.base.fit.ARGS, "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
