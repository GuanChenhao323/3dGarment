"""Check repeated numerical factors in original programs and in distinct validation programs."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from boundary_bundles import encode
from check_plan_evidence import render
from compare_visible_repairs import pair
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from prepare_anonymous import declaration
from seam_fragments import signature
from train_typed_links import split_label

from sewable.gen.train import target_of


def direct(obj):
    by = {}
    for (a, b, f), op in zip(obj["stitches"], obj["relations"], strict=True):
        key = pair(a, b)
        if key in by:
            raise ValueError("Duplicate edge pair")
        c, r, _ = declaration(op)
        by[key] = (split_label(c, float(np.float32(r))), r)
    for key, v in encode(obj).items():
        if len(key) != 2:
            continue
        t, raw = zip(*(by[((key[0], i), (key[1], j))] for i, j, _ in v), strict=True)
        yield (key, v, t), raw


def load_rows(paired, cfg, split, n):
    src = paired / ("program." + split + ".jsonl")
    if digest(src) != cfg[split]["program"]["sha256"]:
        raise ValueError("Wrong paired data")
    found = set()
    for row in islice(records(src), n):
        if row["split"] != split or row["garment_id"] in found:
            raise ValueError("Wrong split")
        found.add(row["garment_id"])
        yield list(direct(json.loads(target_of(row))))
    if len(found) != n:
        raise ValueError("Missing cases")


def classify(x):
    values = np.asarray(x)
    v = values.astype(np.float32).astype(np.float64)
    changing = np.ptp(v, axis=0) > 1.0e-8
    count = int(changing.sum())
    if not count:
        kind = "constant"
    elif values.shape[1] == 1:
        kind = "single"
    elif count == 1:
        kind = "one"
    else:
        kind = "many"
    return kind, changing, values


def repeated(values, mask):
    return int(np.all(np.ptp(values[:, mask], axis=1) == 0))


def run(paired, root, first, published):
    private(root)
    f = root / "typed_fit/all/done.json"
    cfg = read(paired / "paired.json")
    model = read(f)
    index = {}
    cursor = 0
    for key, options in zip(model["keys"], model["vocab"], strict=True):
        for v in options:
            for types, logs, n in model["bank"][cursor]:
                index[tuple(key), tuple(map(tuple, v)), tuple(types)] = (logs, n)
            cursor += 1
    raw = defaultdict(list)
    a, b = (128, 16) if first else (10000, 500)
    for seq in load_rows(paired, cfg, "train", a):
        for key, values in seq:
            raw[key].append(values)
    if not first and raw.keys() != index.keys():
        raise ValueError("Changed cell keys")
    counts = defaultdict(Counter)
    masks = {}
    for key, logs in raw.items():
        kind, mask, x = classify(logs)
        if not first:
            y, n = index[key]
            if len(logs) != n or not np.array_equal(
                np.median(x.astype(np.float32).astype(float), axis=0), y
            ):
                raise ValueError("Inconsistent training program")
        masks[key] = (kind, mask)
        z = counts[kind]
        z.update(
            cells=1,
            instances=len(x),
            stitches=x.size,
            variable=int(mask.sum()) * len(x),
        )
        if kind == "many":
            z["identical"] += repeated(x, mask)
            z["shared_instances"] += int(sum(np.ptp(x[:, mask], axis=1) == 0))
    status = Counter()
    for seq in load_rows(paired, cfg, "val", b):
        tested = wrong = unseen = 0
        for key, v in seq:
            if key not in masks:
                unseen += 1
            else:
                kind, mask = masks[key]
                if kind == "many":
                    tested += 1
                    wrong += 1 - repeated(np.asarray([v]), mask)
        status.update(
            designs=1,
            total=len(seq),
            unknown=unseen,
            affected=int(unseen > 0),
            tested=tested,
            covered=int(tested > 0),
            different=wrong,
            exceptions=int(wrong > 0),
        )
    names = [
        "cells",
        "instances",
        "stitches",
        "variable",
        "identical",
        "shared_instances",
    ]
    reports = {
        "sharedamount_training.csv": [
            {"group": k, **{j: z[j] for j in names}} for k, z in sorted(counts.items())
        ],
        "sharedamount_validation.csv": [dict(status)],
    }
    out = root / "axis_audit" / ("first" if first else "all")
    info = {
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "boundary_bundles",
                "check_plan_evidence",
                "prepare_anonymous",
                "train_typed_links",
                "audit_stitch_novelty",
            )
        ),
        "bank": digest(f),
        "paired": digest(paired / "paired.json"),
        "n": [a, b],
    }
    if not published:
        if (
            not first
            and read(root / "axis_audit/first/done.json")["code"] != info["code"]
        ):
            raise ValueError("Changed audit")
        out.mkdir(parents=True, exist_ok=True)
    for k, t in reports.items():
        file = out / k
        if not file.exists() and not published:
            with file.open("xb") as handle:
                handle.write(render(t))
        if file.read_bytes() != render(t) or (
            published and Path("reports", k).read_bytes() != render(t)
        ):
            raise ValueError("Table drift")
        info[k] = digest(file)
        print(k, info[k])
    done = out / "done.json"
    if not published:
        record_json(done, info)
    if info != read(done):
        raise ValueError("Changed audit receipt")
    print("complete", a, digest(done))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
