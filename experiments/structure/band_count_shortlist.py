"""Retrospective coverage bound on the 26 missing counts. Only the matching total is needed."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import grade_band_degree_totals as grade

pred = grade.pred
store = pred.store
base = grade.base
STUDY = "band_count_shortlist_v2"
SPEC = Path("docs/band-count-shortlist.md")
HISTORY = "6d8fa1a8f71e3a6c437f61cd241de3baa7336c873884ac7ed9474e4132c3affe"
ARCHIVES = {**grade.SOURCES, grade.STUDY: HISTORY}
FIELDS = ("incidence", "oriented", "exact", "named")


def retrieve(s, constrained, bank, raw, z, original, pair, p):
    if pair == p["initial"]:
        raise ValueError("Already covered")
    for k in pred.ARMS:
        if p["orders"][k][0] == pair:
            plan, err = grade.resolve(p, original, k)
            return plan, err, k
    # All three keys supplied to the original generator are identical. It
    # solves this pair once and uses aliases for the other two entries.
    x = pred.generate(
        s, constrained, bank, raw, z, original, {k: [pair] for k in pred.ARMS}
    )
    plan, err = grade.resolve(x, original, "intact")
    return plan, err, "new"


def tables(rows):
    sub = [r for r in rows if r["missing"]]
    if len(sub) != 26:
        raise ValueError("Cohort")
    totals = []
    for budget in range(1, 5):
        for mode in ("at", "through"):
            sel = [
                r
                for r in sub
                if r["position"] == budget
                or (mode == "through" and 0 < r["position"] < budget)
            ]
            totals.append(
                {
                    "mode": mode,
                    "rank": budget,
                    "n": len(sub),
                    "pair": len(sel),
                    "failed": sum(bool(r["error"]) for r in sel),
                    "already_tried": sum(r["solver_origin"] != "new" for r in sel),
                    **{k: sum(r["scores"][k] for r in sel) for k in FIELDS},
                }
            )
    return {"band_count_shortlist.csv": totals}


@torch.no_grad()
def run(
    features, data, serial, plain, paired, root, tower, cells, refs, full, published
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.private(root)
    path = root / grade.STUDY / "all/band_totals_gate.csv"
    with path.open(encoding="ascii") as f:
        if list(csv.DictReader(f)) != [{"draw": "0", "expand": "1"}]:
            raise ValueError("Closed gate")
    m, scores, h = pred.base.load_bank(
        root, features, data, serial, plain, tower, cells, pred.FIT
    )
    keys, vocab, _, _ = pred.base.fit.reg.train_rows(data, paired, {"paired": h}, 10000)
    s = pred.dec.Search(keys, vocab)
    constrained = pred.constrain(s)
    raw, z = scores["height"]
    z = z.astype(np.float64)
    cohort = base.old.cohort(paired, refs)
    if read(root / grade.STUDY / "protocol.json")["refs"] != digest(refs):
        raise ValueError("Reference")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "paired": h,
        "refs": digest(refs),
        "gate": digest(path),
        "modules": [digest(Path(m.__file__)) for m in (pred, base, store, grade)],
    }

    def process(i, items, sig):
        p, control, a, b = items
        if (
            b["input"][pred.STUDY] != sig[pred.STUDY]
            or p["input"][pred.base.STUDY] != sig[pred.base.STUDY]
        ):
            raise ValueError("Mixed ranks")
        if not b["missing"]:
            return {"missing": 0}
        if not a["novel"] or a["outputs"]["union"]["stitches"]:
            raise ValueError("Different misses")
        ref = cohort[i - 1]
        obj = json.loads(ref["geometry_text"])
        totals = [len(obj["panels"]), len(obj["stitches"])]
        menu = p["orders"]["split"]
        if int(totals in menu) != b["scores"]["split"]["top4"]:
            raise ValueError("Different list")
        if totals not in menu:
            return {"missing": 1, "position": 0}
        rank = menu.index(totals)
        plan, err, source = retrieve(
            s,
            constrained,
            m["bank"],
            raw[i - 1],
            z[i - 1],
            control["plans"]["height"],
            menu[rank],
            p,
        )
        result = base.grade(
            plan, base.old.structure(obj), base.expected(*base.reference(ref))
        )
        if result["both"] == bool(err):
            raise ValueError("Changed count")
        if not rank and any(b["scores"]["split"][k] != result[k] for k in FIELDS):
            raise ValueError("Top-one drift")
        return {
            "missing": 1,
            "position": rank + 1,
            "solver_origin": source,
            "error": err,
            "scores": {k: result[k] for k in FIELDS},
            "plan": plan,
        }

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in (*pred.base.fit.ARGS, "refs"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
