"""Read one gather amount across the subdivisions of a directed panel interface."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_stitch_address_table import config
from grade_gather_order import READOUT
from paired_program_peers import archive
from predict_stitch_program import digest
from read_gather_order import PLAN as PREVIOUS
from read_gather_order import PRED
from seam_fragments import signature
from select_by_draft import predictions
from visual_gather_votes import FEATURES, choices, features, weights

from sewable.gen.stitch_program import expand
from sewable.gen.train import target_of

PLAN = Path("docs/interface-gather.md")
NEW = ("prior", "shared", "rotate", "center")


def grouped(ops):
    groups = defaultdict(list)
    for op in ops:
        if op[0] == "gather":
            groups[(op[1][0], op[2][0])].append(op[3])
    return groups


def training(path, cases):
    bins = defaultdict(list)
    ids = set()
    total = multi = varied = 0
    for i, row in enumerate(records(path / "program.train.jsonl")):
        if row["split"] != "train" or row["design_id"] in ids:
            raise ValueError("Not an independent training design")
        ids.add(row["design_id"])
        obj = json.loads(target_of(row))
        for key, values in grouped(expand(obj, obj.pop("relations"))).items():
            bins[key].append((i, median(values)))
            total += len(values)
            multi += int(len(values) > 1)
            varied += int(len(set(values)) > 1)
    if (
        len(ids) != 10000
        or total != 55096
        or ids.intersection(c["design_id"] for c in cases)
    ):
        raise ValueError("Wrong training cohort")
    return bins, {
        "seams": total,
        "interfaces": sum(map(len, bins.values())),
        "multi": multi,
        "varied": varied,
        "keys": len(bins),
    }


def predict(values, coef, lengths, raw):
    if not len(raw) or len(raw) != len(lengths) or min(lengths) < 0:
        raise ValueError("Receiver length")
    if (
        len(values) != len(coef)
        or not np.isclose(coef.sum(), 1)
        or not np.isfinite(coef).all()
    ):
        raise ValueError("Invalid regression")
    mat = np.column_stack(
        (np.full(len(values), 1 / len(values)), coef, np.roll(coef, len(values) // 2))
    )
    votes = choices(values, mat, max(lengths), median(raw))
    mean = np.exp(np.log(values) @ coef).clip(values.min(), values.max())
    return {
        "prior": votes["frequency"],
        "shared": votes["image"],
        "rotate": votes["rotated"],
        "center": float(mean),
    }


def plan(old, prior, queries, rank):
    if old.keys() != prior.keys():
        raise ValueError("Query identity")
    out = {}
    groups = defaultdict(list)
    for k, item in old.items():
        t, a, b, *_ = json.loads(item["address"])
        raw = item["values"]["emitted"]
        if t != "gather" or raw != prior[k]["raw"]:
            raise ValueError("Emission mismatch")
        key = (a[0], b[0])
        groups[key].append(k)
        out[k] = {
            "key": key,
            "length": prior[k]["length"],
            "raw": raw,
            "values": dict.fromkeys(NEW, raw),
        }
    for key, slots in groups.items():
        queries[key].append((rank, slots))
    return out


def fill(plans, bins, queries, x, q):
    for key, items in queries.items():
        obs = bins.get(key, [])
        for i, slots in items:
            for k in slots:
                plans[i][k].update(support=len(obs), size=len(slots))
        if len(obs) < 10:
            continue
        ids, amounts = zip(*obs, strict=True)
        if len(set(ids)) != len(ids):
            raise ValueError("Repeated design")
        for a, b in ((1, 8), (9, 500)):
            batch = [(i, slots) for i, slots in items if a <= i <= b]
            if not batch:
                continue
            w = weights(x[list(ids)], q[[i - 1 for i, _ in batch]])
            for (i, slots), coef in zip(batch, w.T, strict=True):
                rows = [plans[i][k] for k in slots]
                values = predict(
                    np.asarray(amounts),
                    coef,
                    [r["length"] for r in rows],
                    [r["raw"] for r in rows],
                )
                for row in rows:
                    row["values"] = values


def run(data, features_path, val, root, first):
    old = root / "gather_order"
    src = root / "visual_gather"
    meta, of = inputs(old, "all", "read_gather_order")
    fitted, sf = inputs(src, "all", "visual_gather_votes")
    if (
        digest(old / "all/done.json") != READOUT
        or digest(src / "all/done.json") != PRED
        or meta["plan"] != digest(PREVIOUS)
        or fitted["training"] != config(data)
        or fitted["features"] != FEATURES
    ):
        raise ValueError("Different source")
    cases = predictions(val)[0]["cases"]
    bins, stats = training(data, cases)
    print("training", stats, flush=True)
    x, q = features(features_path)
    plans = {}
    queries = defaultdict(list)
    for i in range(1, 9 if first else 501):
        row = checked(old, of, i)
        prior = checked(src, sf, i)
        if row["input"][1] != sf[f"case_{i:03d}.json"]:
            raise ValueError("Input mismatch")
        plans[i] = plan(row["plans"], prior["plan"], queries, i)
    fill(plans, bins, queries, x, q)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "training": stats,
        "source": [READOUT, PRED, FEATURES],
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "read_gather_order",
                    "grade_gather_order",
                    "visual_gather_votes",
                    "paired_program_peers",
                    "select_by_draft",
                    "fit_stitch_address_table",
                )
            ),
        },
    }
    out = root / "interface_gather"

    def one(i, name):
        return {"input": [of[name], sf[name]], "plans": plans[i]}

    archive(out, stamp, first, one)
    print(
        "plans",
        sum(map(len, plans.values())),
        digest(out / ("first" if first else "all") / "done.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "features_path", "val", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
