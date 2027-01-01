"""Image-only local retrieval conditioned on a generated refinement and its addresses."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import cycle_amount_witness as w
from experiments.structure import receiver_joint_choice as visual

STUDY = "retrieve_cycle_amounts"
SPEC = Path("docs/cycle-amount-retrieval.md")
PLANS = ("counts", "shape")
ARMS = ("median", "nearest", "vote", "shift")
store = w.store


def choose(points, ranks, sim, code):
    ids = np.lexsort((ranks, -sim[ranks]))[:32]
    p = points[ids]
    active = np.array(code) > 0
    denom = p[:, active] + (np.array(code)[active] < 3)
    if np.any(denom <= 0):
        raise ValueError("Bad denominator")
    close = (
        np.abs(p[:, None, active] - p[None, :, active]) * 150 / denom[None, :, :] <= 3
    )
    votes = close.all(2).sum(1)
    return ids, int(votes.argmax())


def materialize(ops, positions, points):
    for j, amount in zip(positions, points, strict=True):
        if ops[j]:
            ops[j] = [*ops[j][:2], float(amount)]
        elif amount:
            raise ValueError("Unexpected ordinary amount")


def predict(plan, book, sims):
    if "actions" not in plan:
        return {"failure": plan["failure"]}
    data = w.grade.named(plan)
    groups = w.bundles(plan, data, book)
    ids = {a: i for i, (a, _, _) in enumerate(data[1])}
    outputs = {k: plan["operations"].copy() for k in ARMS}
    logs = []
    used = []
    for nodes, marks, ranks, points, _, _ in groups:
        code = [
            0 if t[0] == "seam_equal" else 1 if t[0] == "ease" else 3 for t in marks
        ]
        positions = [ids[u] for u in nodes]
        used.extend(positions)
        idx, best = choose(points, ranks, sims[0], code)
        shifted, other = choose(points, ranks, sims[1], code)
        for k, x in (
            ("nearest", idx[0]),
            ("vote", idx[best]),
            ("shift", shifted[other]),
        ):
            materialize(outputs[k], positions, points[x])
        logs.append(
            {
                "positions": positions,
                "list": points[idx].tolist(),
                "vote": best,
                "rows": ranks[idx].tolist(),
                "shift": int(ranks[shifted[other]]),
            }
        )
    if sorted(used) != list(range(len(ids))):
        raise ValueError("Missing position")
    return {"commands": outputs, "records": logs}


@torch.no_grad()
def run(root, paired, data, features, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = read(root / w.prev.phys.STUDY / "protocol.json")
    fit = root / "regional_fit/all/done.json"
    if not (
        cfg["paired"] == digest(paired / "paired.json")
        and digest(fit) == w.pred.height.fit.FIT
        and cfg["code"] == digest(Path(w.prev.phys.__file__))
    ):
        raise ValueError("Input mismatch")
    book = w.inventory(data, paired, cfg, read(fit))
    sims = visual.visual(root, features, tower, cells, cfg["paired"])
    if sims.shape != (500, 10000) or not np.isfinite(sims).all():
        raise ValueError("Invalid similarities")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "sources": [digest(Path(m.__file__)) for m in (visual, w)],
        "fit": digest(fit),
        "paired": cfg["paired"],
        "data": digest(data / "protocol.json"),
        "archives": {w.prev.phys.STUDY: w.DRAW},
    }

    def process(i, items, sig):
        queries = sims[[i - 1, (i - 1 + 250) % 500]]
        return {
            "outputs": {k: predict(items[0]["plans"][k], book, queries) for k in PLANS}
        }

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "data", "features", "tower", "cells"):
        p.add_argument(k, type=Path)
    for k in ("--full", "--published"):
        p.add_argument(k, action="store_true")
    run(**vars(p.parse_args()))
