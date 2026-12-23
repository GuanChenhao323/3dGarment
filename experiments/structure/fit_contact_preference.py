"""Fit on sealed out-of-fit assemblies or select one S74 layout without a reference."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import scipy
import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import contact_preference as ranker
from experiments.structure import neighborhood_exact as exact

shadow = ranker.shadow
src = shadow.src
base = shadow.base
SPEC = Path("docs/contact-preference.md")
TRAIN = shadow.STUDY + "_rank"
STUDY = TRAIN + "_draw"
DEV = exact.PRED
METHODS = ("old", "base", "local", "shift", "shuffle")


def protocol(features, paired, shadow_hash, fit_hash=None):
    d = {
        "code": digest(Path(__file__)),
        "features": digest(Path(ranker.__file__)),
        "spec": digest(SPEC),
        "shadow": shadow.protocol(features, paired),
        "inputs": shadow_hash,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "catalog": digest(Path(exact.__file__)),
    }
    if fit_hash:
        d.update(fit=fit_hash, development=DEV)
    return d


def feature_hash(x):
    return hashlib.sha256(np.asarray(x, dtype="<f8").tobytes()).hexdigest()


def positive(ref, ids, cat):
    if not ids:
        return -1
    k = ranker.graph_id(cat, ref)
    return k if k < len(ids) else -1


def targets(paired):
    bank = ranker.Refined()
    labels = {}
    for i, _, obj in base.rows(paired, "program", 0, shadow.FIT + shadow.N):
        ref = {"slots": [p["name"] for p in obj["panels"]], "stitches": obj["stitches"]}
        key = ranker.graph_id(bank, ref)
        if i == shadow.FIT:
            cutoff = bank.n
        if i > shadow.FIT:
            labels[i - shadow.FIT] = (ref, int(key >= cutoff))
    if len(labels) != shadow.N:
        raise ValueError("Missing training labels")
    return labels


def select(matrix, params):
    coef = np.asarray(params["coef"])
    values = matrix[:, : len(coef)] @ coef
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite utility")
    return int(np.argmax(values))


def predict(row, ids, x, other, params):
    if not ids:
        return dict.fromkeys(METHODS, -1)
    if not np.array_equal(x[:, : ranker.BASE], other[:, : ranker.BASE]):
        raise ValueError("Shift changed base")
    winners = {"old": row["old"]}
    for m in METHODS[1:]:
        w = select(other if m == "shift" else x, params["local" if m == "shift" else m])
        winners[m] = ids[w]
    return winners


def example(bank, i, row, train, truth, params):
    ids, cat = ranker.representatives(row)
    x = ranker.matrix(row, ids, bank, i - 1)
    info = {"rank": i, "ids": ids, "matrix": feature_hash(x)}
    if train:
        if row["train_index"] != shadow.FIT + i:
            raise ValueError("Misaligned training")
        ref, novel = truth[i]
        y = positive(ref, ids, cat)
        info.update(positive=y, novel=novel)
        return info, (x, y) if y >= 0 and len(ids) > 1 else None
    v = ranker.matrix(row, ids, bank, (i - 1 + 250) % 500)
    info.update(shift=feature_hash(v), chosen=predict(row, ids, x, v, params))
    return info, None


def counts(rows):
    out = []
    for novel in (None, 0, 1):
        v = [r for r in rows if novel is None or r["novel"] == novel]
        out.append(
            {
                "novel": novel,
                "n": len(v),
                "empty": sum(not r["ids"] for r in v),
                "candidates": sum(len(r["ids"]) for r in v),
                "absent": sum(r["positive"] < 0 for r in v),
                "correct_only": sum(
                    r["positive"] == 0 and len(r["ids"]) == 1 for r in v
                ),
                "old_correct": sum(r["positive"] == 0 for r in v),
                "old_error_available": sum(r["positive"] > 0 for r in v),
                "informative": sum(r["positive"] >= 0 and len(r["ids"]) > 1 for r in v),
            }
        )
    return out


def record(out, name, value, published):
    p = out / name
    if published:
        if read(p) != value:
            raise ValueError("Fit replay drift")
    else:
        record_json(p, value)
    return digest(p)


def run(features, root, paired, tower, cells, shadow_hash, fit_hash, published):
    private(root)
    torch.set_num_threads(1)
    train = fit_hash is None
    # The full shadow receipt is mandatory before loading held-out training charts.
    inputs = src.archive(
        root, shadow.STUDY, shadow.protocol(features, paired), shadow_hash
    )
    if len(inputs[1]) != shadow.N:
        raise ValueError("Incomplete shadow")
    if not train:
        fit = src.archive(
            root, TRAIN, protocol(features, paired, shadow_hash), fit_hash
        )
        if digest(fit[0] / "fit_all.json") != fit[1]["fit_all.json"]:
            raise ValueError("Missing parameters")
        params = read(fit[0] / "fit_all.json")["params"]
        inputs = src.archive(root, src.STUDY, src.protocol(features, paired), DEV)
    else:
        params = None
    out = root / (TRAIN if train else STUDY)
    out.mkdir(exist_ok=True)
    stamp = record(
        out,
        "protocol.json",
        protocol(features, paired, shadow_hash, fit_hash),
        published,
    )
    bank = ranker.evidence(features, tower, cells, paired, train)
    print("evidence", train, bank.ridge.shape, flush=True)
    truth = targets(paired) if train else None
    for part, ids in (
        ("first", PILOT),
        ("all", range(1, 1 + (shadow.N if train else 500))),
    ):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        rows = []
        training = []
        for i in ids:
            f = f"case_{i:03d}.json"
            row = checked(*inputs, i)
            result, pair = example(bank, i, row, train, truth, params)
            result.update(source=stamp, input=inputs[1][f])
            files[f] = record(
                out, f, result, published or (part == "all" and i in PILOT)
            )
            rows.append(result)
            if pair is not None:
                training.append(pair)
            if i % 200 == 0:
                print(i, flush=True)
        if train:
            if not training:
                raise ValueError("No training pairs")
            value = {"params": ranker.train(training), "counts": counts(rows)}
            f = "fit_" + part + ".json"
            files[f] = record(out, f, value, published)
            print(
                value["counts"],
                {k: (v["pairs"], v["iterations"]) for k, v in value["params"].items()},
                flush=True,
            )
        if not published:
            finish(out, part, files)
        if read(out / part / "done.json")["files"] != files:
            raise ValueError("Different receipt")
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "tower", "cells"):
        p.add_argument(k, type=Path)
    p.add_argument("--shadow-hash", required=True)
    p.add_argument("--fit-hash")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
