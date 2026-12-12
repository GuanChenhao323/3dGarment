"""Evaluate scalar length, direction and rule execution without supplying targets to the predictor."""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np
from fit_visual_mates import ARMS, BATCH, CATEGORIES, EPOCHS, SEEDS, VIEWS, examples
from predict_stitch_program import digest, read, record_json
from project_mate_length import interval, metrics, project

STAGES = ("prior", "project", "factor", "oracle")
KINDS = ("all", "seam_equal", "ease", "gather")


def decode(anchor, logits, prior, amount):
    """Decode without access to a reference partner, label or design identity."""
    j = int(np.argmax(logits))
    cat = CATEGORIES[j]
    raw = anchor * math.exp(float(prior[j]))
    multiplier = math.exp(float(amount[j]))
    v = (
        1.0
        if j == 0
        else max(0.0, min(0.5, multiplier - 1)) if j < 3 else max(1.1, multiplier)
    )
    projected = project(raw, [interval(anchor, *cat, v)])
    return cat, v, raw, projected


def measure(x, y, out):
    cat, v, raw, solved = decode(x.length, *out)
    true = y.kind, y.first_long
    correct = cat == true
    replace = project(raw, [interval(x.length, *cat, y.factor)]) if correct else solved
    oracle = project(raw, [interval(x.length, *true, y.factor)])
    r = {
        "n": 1,
        "class_ok": int(correct),
        "kind_ok": int(cat[0] == y.kind),
        "gather_pred": int(cat[0] == "gather"),
        "gather_true": int(y.kind == "gather"),
        "gather_match": int(correct and y.kind == "gather"),
        "gather_abs": abs(v - y.factor) if correct and y.kind == "gather" else 0.0,
        "gather_close": int(
            correct and y.kind == "gather" and abs(v - y.factor) <= 0.05
        ),
    }
    for s, value in zip(STAGES, (raw, solved, replace, oracle), strict=True):
        for k, z in metrics(x.length, value, y).items():
            r[s + "_" + k] = z
    r["fix"] = int(r["project_both"] > r["prior_both"])
    r["harm"] = int(r["project_both"] < r["prior_both"])
    return r


def predictions(folder, info, n):
    order = None
    for view in VIEWS:
        for arm in ARMS:
            path = folder / (view + "_" + arm)
            check = read(path / "done.json")
            if (check["arm"], check["view"], check["seed"], check["steps"]) != (
                arm,
                view,
                info["seed"],
                math.ceil(info["sizes"][0] / BATCH) * info["epochs"],
            ):
                raise ValueError("Wrong checkpoint")
            if order is None:
                order = check["order"]
            if order != check["order"] or any(
                digest(path / k) != v for k, v in check["digest"].items()
            ):
                raise ValueError("Changed order or output")
            for source in ("aligned", "shift"):
                with np.load(path / (source + ".npz"), allow_pickle=False) as f:
                    arrays = tuple(f[k] for k in ("logits", "prior", "amount"))
                if any(t.shape != (n, 5) or not np.isfinite(t).all() for t in arrays):
                    raise ValueError("Lost prediction")
                if source == "aligned":
                    saved = arrays
                elif view == "blind":
                    if not all(
                        np.array_equal(x, y) for x, y in zip(saved, arrays, strict=True)
                    ):
                        raise ValueError("Blind prediction changed with image order")
                    continue
                yield view if source == "aligned" else "shift", arm, arrays


def evaluate(folder, paired, out):
    info = read(folder / "protocol.json")
    pilot = info["pilot"]
    sizes = [128, 32] if pilot else [10000, 500]
    if (
        info["pairs"] != digest(paired / "paired.json")
        or info["sizes"] != sizes
        or info["seed"] not in SEEDS
        or info["epochs"] != (2 if pilot else EPOCHS)
        or info["batch"] != BATCH
        or info["code"] != digest(Path(__file__).with_name("fit_visual_mates.py"))
        or info["reader"] != digest(Path(__file__).with_name("probe_mate_length.py"))
        or digest(paired / "program.val.jsonl")
        != read(paired / "paired.json")["val"]["program"]["sha256"]
    ):
        raise ValueError("Unexpected data or model")
    val = list(examples(paired, "val", sizes[1]))
    n = sum(len(pairs) for _, pairs in val)
    if len(val) != sizes[1] or n != info["seams"][1] or (not pilot and n != 12022):
        raise ValueError("Changed denominator")
    support = Path("reports/stitch_validation_support_500.csv")
    if pilot:
        seen = [-1] * len(val)
    else:
        with support.open() as f:
            labels = list(csv.DictReader(f))
        if [int(r["rank"]) for r in labels] != list(range(1, len(val) + 1)):
            raise ValueError("Invalid support order")
        seen = [int(r["exact"]) for r in labels]
    rows = []
    hashes = {}
    for view, arm, arrays in predictions(folder, info, n):
        offset = 0
        for rank, (_, pairs) in enumerate(val, 1):
            counts = {k: Counter() for k in KINDS}
            for x, y in pairs:
                scores = measure(x, y, [t[offset] for t in arrays])
                counts["all"].update(scores)
                counts[y.kind].update(scores)
                offset += 1
            for kind in KINDS:
                rows.append(
                    {
                        "rank": rank,
                        "seen": seen[rank - 1],
                        "view": view,
                        "arm": arm,
                        "kind": kind,
                        **counts[kind],
                    }
                )
        if offset != n:
            raise ValueError("Incomplete scoring")
        if view != "shift":
            hashes[view + "_" + arm] = digest(folder / (view + "_" + arm) / "done.json")
        print(
            info["seed"],
            view,
            arm,
            *[
                sum(
                    r[stage + "_both"]
                    for r in rows
                    if r["kind"] == "all" and r["view"] == view and r["arm"] == arm
                )
                for stage in STAGES
            ],
            flush=True,
        )
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "protocol.json",
        {
            "fit": digest(folder / "protocol.json"),
            "models": hashes,
            "code": digest(Path(__file__)),
            "metrics": digest(Path(__file__).with_name("project_mate_length.py")),
            "support": None if pilot else digest(support),
        },
    )
    with (out / "counts.csv").open("x", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(max(rows, key=len)), restval=0, lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "paired", "out"):
        p.add_argument(k, type=Path)
    evaluate(**vars(p.parse_args()))
