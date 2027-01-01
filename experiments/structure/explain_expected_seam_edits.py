"""Decompose directed utility and realized error by changes to the number of stitches."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from predict_stitch_program import digest, read

from experiments.structure import grade_expected_seam_edits as grade

pred = grade.pred
REPORT = Path("reports/seam_edits_direction.csv")


def decompose(edge, joint, left, right):
    # Structural and typed utilities are both larger when estimated loss is smaller.
    cost = float(edge[left].sum() - edge[right].sum())
    gain = float(joint[right].sum() - joint[left].sum())
    penalty = edge - joint
    paid = float(penalty[left].sum())
    saved = paid - float(penalty[right].sum())
    if min(cost, gain, float(penalty.min())) < -1e-5 or abs(saved - cost - gain) > 1e-6:
        raise ValueError("Objective decomposition failed")
    return cost, gain, saved


def audit(search, plans, z, edges, typed, idx):
    left, right = plans["late"], plans["joint"]
    if not z["layout"]:
        if left != right and any(
            left.get(k) != right.get(k) for k in ("stitches", "operations", "picks")
        ):
            raise ValueError("Same layout but different commands")
        return "unchanged", np.zeros(3)
    if "actions" not in left or "actions" not in right:
        return "invalid", np.zeros(3)
    selected = [search.offsets[:-1] + np.array(q["picks"]) for q in (left, right)]
    vals = decompose(edges[idx], typed[idx], *selected)
    d = len(right["stitches"]) - len(left["stitches"])
    return "shorter" if d < 0 else "longer" if d > 0 else "same_count", np.array(vals)


def tables(seq):
    rows = []
    for group in ("all", "novel"):
        for label in ("shorter", "longer", "same_count", "invalid", "unchanged"):
            sub = [
                (r, v) for k, r, v in seq if k == label and (group == "all" or r[group])
            ]
            rec = {"group": group, "change": label, "n": len(sub)}
            for j, m in enumerate(
                ("expected_pair_cost", "expected_item_gain", "penalty_saved")
            ):
                rec[m + "_millionths"] = round(1e6 * sum(v[j] for _, v in sub))
            for m in (
                "pred",
                "match",
                "side",
                "hits",
                "pair_loss",
                "item_loss",
                "both",
                "incidence",
                "oriented",
                "named",
            ):
                d = [r["scores"]["joint"][m] - r["scores"]["late"][m] for r, _ in sub]
                rec[m + "_delta"] = sum(d)
                if m in ("both", "incidence", "item_loss", "oriented", "named"):
                    rec[m + "_higher"] = sum(x > 0 for x in d)
                    rec[m + "_lower"] = sum(x < 0 for x in d)
            rows.append(rec)
    return rows


@torch.no_grad()
def run(
    features, data, serial, plain, paired, root, tower, cells, receipt, full, published
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store = pred.store.old
    store.private(root)
    path = root / grade.STUDY
    sealed = store.bind(path, receipt)
    cfg = read(path / "protocol.json")
    source = root / pred.STUDY
    draws = store.bind(source, cfg["archives"][pred.STUDY])
    m, scores, h = pred.base.load_bank(
        root, features, data, serial, plain, tower, cells, pred.prev.FIT
    )
    if not (
        h == cfg["paired"] == digest(paired / "paired.json")
        and cfg["code"] == digest(Path(grade.__file__))
        and read(source / "protocol.json")["code"] == digest(Path(pred.__file__))
    ):
        raise ValueError("Changed model")
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    search = pred.dec.Search(keys, vocab)
    n = 500 if full else 8
    value = pred.utilities(
        search, m["bank"], scores["height"][0][:n], np.array(m["parent"])
    )
    flags = defaultdict(set)
    for i, (key, opts) in enumerate(zip(keys, vocab, strict=True)):
        if len(key) == 2:
            for v in opts:
                for x, y, f in v:
                    flags[i, x, y, f % 2].add(f // 2)
    if len(flags) != 2318 or any(len(s) != 1 for s in flags.values()):
        raise ValueError("Source order splits scored flip classes")
    seq = []
    for j in range(n):
        z = store.checked(path, sealed, j + 1)
        item = store.checked(source, draws, j + 1)
        if z["input"][pred.STUDY] != draws[f"case_{j + 1:03d}.json"]:
            raise ValueError("Broken join")
        p = item["plans"]
        for k in ("joint", "edge"):
            pred.dec.check(search, m["bank"], p[k], value[k][1][j], value[k][0][j])
        pred.dec.check(
            search, m["bank"], p["late"], value["joint"][1][j], value["edge"][0][j]
        )
        direction, d = audit(search, p, z, value["edge"][0], value["joint"][0], j)
        seq.append((direction, z, d))
    b = render(tables(seq))
    if published and full and b != REPORT.read_bytes():
        raise ValueError("Changed aggregate")
    print(b.decode("ascii"), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in pred.base.fit.ARGS:
        cli.add_argument(k, type=Path)
    cli.add_argument("receipt")
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
